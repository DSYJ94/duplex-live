"""Sample the native vLLM foreground and retain the exact behavior token scores."""

import math
from types import SimpleNamespace
from uuid import uuid4

from duplex_v2.foreground_contract import BACKCHANNEL, WAIT, action_token_ids
from duplex_v2.rollout_policy import tokens_for_version


class ForegroundRolloutCodec:
    def __init__(self, tokenizer, model_config):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.parser import ParserManager

        self.tokenizer, self.model_config = tokenizer, model_config
        if action_token_ids(tokenizer) != {WAIT: 248077, BACKCHANNEL: 248078}:
            raise ValueError('The rollout tokenizer does not carry the two pinned foreground action rows')
        self._chat_request = ChatCompletionRequest
        self._parser = ParserManager.get_parser(tool_parser_name='qwen3_coder', reasoning_parser_name='qwen3',
                                                enable_auto_tools=True, model_name=model_config.model, tokenizer=tokenizer)

    def prompt_ids(self, request):
        tools = request['tools']
        template = request['chat_template_kwargs']
        rendered = self.tokenizer.apply_chat_template(request['messages'], tools=tools, tokenize=False,
                                                      add_generation_prompt=True, **template)
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        if not prompt_ids:
            raise ValueError('The rollout chat template produced no prompt tokens')
        return prompt_ids

    def choice(self, request, completion, prompt_ids, tokens):
        tools, template = request['tools'], request['chat_template_kwargs']
        chat = self._chat_request(model=self.model_config.model, messages=request['messages'],
                                  chat_template_kwargs=template, **({'tools': tools, 'tool_choice': 'auto'} if tools else {}))
        parser = self._parser(self.tokenizer, chat.tools, model_config=self.model_config, chat_template_kwargs=template)
        parser.set_prompt_token_ids(prompt_ids)
        _, text, calls = parser.parse(completion.text, chat, enable_auto_tools=bool(tools),
                                     model_output_token_ids=tokens)
        finish = completion.finish_reason
        if calls and finish == 'stop':
            finish = 'tool_calls'
        elif text and '<tool_call>' in text:
            finish = 'invalid_tool'
        return dict(finish_reason=finish, message=dict(content=text, tool_calls=[
            dict(type='function', function=dict(name=call.name, arguments=call.arguments)) for call in calls or []]))


class NativeRolloutSampler:
    def __init__(self, engine, *, temperature):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        if engine.model_config.logprobs_mode != 'processed_logprobs':
            raise ValueError('Online sampling needs processed log probabilities from vLLM')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Online sampling requires a positive temperature')
        self.engine, self.temperature = engine, temperature
        self.codec = ForegroundRolloutCodec(engine.get_tokenizer(), engine.model_config)
        self._sampling_params = SamplingParams
        self._final_only = RequestOutputKind.FINAL_ONLY

    async def __call__(self, request, version, *, seed):
        prompt_ids = self.codec.prompt_ids(request)
        params = self._sampling_params(temperature=self.temperature, top_p=1., top_k=0, min_p=0.,
                                       repetition_penalty=1., frequency_penalty=0., presence_penalty=0.,
                                       max_tokens=240, logprobs=0, skip_special_tokens=False,
                                       output_kind=self._final_only, seed=seed)
        if params.temperature != self.temperature:
            raise ValueError('vLLM changed the declared sampling temperature')
        completed = None
        async for output in self.engine.generate(dict(prompt_token_ids=prompt_ids), params, uuid4().hex):
            if completed is not None or not output.finished or len(output.outputs) != 1:
                raise RuntimeError('Expected one final native rollout completion')
            completed = output
        if completed is None or completed.prompt_token_ids != prompt_ids:
            raise RuntimeError('vLLM did not return the exact compiled rollout prompt')

        completion = completed.outputs[0]
        tokens = tokens_for_version(completion, version)
        if (completion.logprobs is None or len(tokens) != len(completion.logprobs)
                or any(token not in row for token, row in zip(tokens, completion.logprobs))):
            raise RuntimeError('vLLM did not score every sampled rollout token')
        behavior = [row[token].logprob for token, row in zip(tokens, completion.logprobs, strict=True)]
        return dict(prompt_token_ids=prompt_ids, completion=completion, behavior_logprobs=behavior,
                    sampling_temperature=params.temperature, choice=self.codec.choice(request, completion, prompt_ids, tokens))


class LearnerPathRolloutSampler:
    """Run the ordinary rollout request through a verified frozen learner-path model."""

    def __init__(self, reference, codec, *, temperature):
        self._reference, self._codec, self._temperature = reference, codec, temperature

    async def __call__(self, request, version, *, seed):
        prompt = self._codec.prompt_ids(request)
        tokens, behavior, finish = await self._reference.sample(prompt, version, temperature=self._temperature, seed=seed)
        completion = SimpleNamespace(token_ids=tokens, finish_reason=finish,
                                     text=self._codec.tokenizer.decode(tokens, skip_special_tokens=False),
                                     weight_versions=[SimpleNamespace(start=0, end=len(tokens), version=version)])
        return dict(prompt_token_ids=prompt, completion=completion, behavior_logprobs=behavior,
                    sampling_temperature=self._temperature, choice=self._codec.choice(request, completion, prompt, tokens))
