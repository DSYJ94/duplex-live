"""Observe the native text read point on paced, free-running PersonaPlex replays."""
from collections import deque
from contextlib import contextmanager, nullcontext


class AnswerOnset:
    def __init__(self, generator, tokenizer, user_release):
        self.generator = generator
        self.tokenizer = tokenizer
        self.user_release = user_release
        self.delay = generator.max_delay
        if self.delay < 0 or generator.lm_model.delays[0] != 0:
            raise ValueError('Expected the pinned unshifted text lane and its output delay')
        self.states = deque(maxlen=self.delay + 1)
        self.input_frame = None
        self.feature = None
        self.feature_frame = self.output_frame = None
        self.early_text_frames = 0

    @contextmanager
    def observing(self):
        generator = self.generator
        original = generator.process_transformer_output
        override = vars(generator).get('process_transformer_output')

        def record(hidden, *args, **kwargs):
            if self.input_frame is not None and self.feature is None:
                if hidden.ndim != 3 or hidden.shape[:2] != (1, 1):
                    raise ValueError('Expected one native hidden state on a real microphone tick')
                offset = generator._streaming_state.offset
                if self.states and offset != self.states[-1][0] + 1:
                    raise ValueError('Native stream skipped an observed model position')
                # The upstream CUDA graph reuses its output storage on the next tick.
                self.states.append((offset, self.input_frame, hidden[0, 0].detach().clone()))
            return original(hidden, *args, **kwargs)

        generator.process_transformer_output = record
        try:
            yield self
        finally:
            if override is None:
                del generator.process_transformer_output
            else:
                generator.process_transformer_output = override

    def observe_token(self, token):
        if (token is None or token <= 4 or token >= self.tokenizer.vocab_size()
                or self.tokenizer.is_control(token) or self.tokenizer.is_unknown(token)
                or self.tokenizer.is_byte(token) or self.tokenizer.is_unused(token)
                or not any(char.isalnum() for char in self.tokenizer.id_to_piece(token))):
            return
        if self.input_frame < self.user_release:
            self.early_text_frames += 1
            return
        if self.feature is not None:
            return
        if not self.states or self.states[-1][1] != self.input_frame:
            raise ValueError('No observed native state on the emitted-text tick')
        target = self.states[-1][0] - self.delay
        matches = [state for state in self.states if state[0] == target]
        if not matches:
            return  # The emitted token can still belong to the pre-observation warmup.
        _, self.feature_frame, vector = matches[0]
        self.output_frame = self.input_frame
        self.feature = vector.float().cpu().contiguous()
        self.states.clear()

    def result(self):
        return dict(early_lexical_frames=self.early_text_frames, state_frame=self.feature_frame,
                    text_emit_frame=self.output_frame, output_delay_frames=self.delay)


def observer(engine, release_frame, enabled):
    if enabled:
        return AnswerOnset(engine.lm_gen, engine.spm, release_frame).observing()
    return nullcontext()
