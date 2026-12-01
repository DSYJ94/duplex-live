"""Diagnose word timing with CTC emissions while preserving the independent wording audit."""
from collections import Counter
import json
from math import ceil
import re

from duplex_v2.ami_audio import pinned_rows, sha256
from duplex_v2.gate_b_audio import RATE, load_clip, write_rows


MODEL_RATE = 16_000
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
SEPARATORS = re.compile(r"""[\s.,?!;:"“”()–—-]+""")
INTEGER = re.compile(r"(?<![\w'])(?:0|[1-9][0-9]{0,5})(?![\w'])")
COMPLEX_NUMBER = re.compile(r"\d[.,/–—-]\d|[+–—-]\s*\d")


def transcript_words(text):
    """Keep voiced words intact and decline unsupported numbers and symbols."""
    parts = SEPARATORS.split(text.replace('’', "'").strip())
    parts = [part for part in parts if part]
    return parts if all(WORD.fullmatch(part) for part in parts) else []


def spoken_target(text):
    """Expand simple exact integers using the independent audit's British convention."""
    if COMPLEX_NUMBER.search(text):
        return []
    if any(char.isdigit() for char in text):
        from num2words import num2words

        text = INTEGER.sub(lambda match: num2words(int(match[0]), lang='en_GB'), text)
    return transcript_words(text)


def ctc_path(log_prob, target, blank):
    """Return the most likely monotone sequence of CTC states, including blanks."""
    import numpy as np

    if not target or not len(log_prob):
        return None
    states = np.full(2 * len(target) + 1, blank)
    states[1::2] = target
    may_skip = (states[2:] != blank) & (states[2:] != states[:-2])
    scores = np.full(len(states), -np.inf)
    scores[0] = 0.
    back = np.empty((len(log_prob), len(states)), dtype=np.int8)
    columns = np.arange(len(states))
    for frame, emission in enumerate(log_prob[:, states]):
        step = np.concatenate(([-np.inf], scores[:-1]))
        skip = np.concatenate(([-np.inf, -np.inf], np.where(may_skip, scores[:-2], -np.inf)))
        choices = np.stack((scores, step, skip))
        offsets = choices.argmax(axis=0)
        back[frame] = offsets
        scores = choices[offsets, columns] + emission
    current = len(states) - 2 + int(scores[-1] >= scores[-2])
    if not np.isfinite(scores[current]):
        return None
    path = np.empty(len(log_prob), dtype=np.int32)
    for frame in range(len(log_prob) - 1, -1, -1):
        path[frame] = current
        current -= int(back[frame, current])
    return path


def align_words(words, vocab, log_prob, samples, stride, receptive):
    """Project word spans onto the unchanged 24 kHz PCM clock."""
    import numpy as np

    if not words:
        return []
    spelling = '|'.join(word.upper() for word in words)
    if any(letter not in vocab for letter in spelling):
        return []
    tokens = [vocab[letter] for letter in spelling]
    path = ctc_path(log_prob, tokens, vocab['<pad>'])
    if path is None:
        return []

    def boundary(frame):
        # Use halfway points between convolution frame centres.
        return min(samples, max(0, round((frame * stride + (receptive - 1 - stride) / 2) * RATE / MODEL_RATE)))

    aligned = []
    first = 0
    for word in words:
        last = first + len(word) - 1
        indices = np.flatnonzero((2 * first + 1 <= path) & (path <= 2 * last + 1) & (path % 2 == 1))
        start, end = boundary(int(indices[0])), boundary(int(indices[-1]) + 1)
        if start >= end:
            return []
        emitted_label = np.asarray(tokens)[(path[indices] - 1) // 2]
        aligned.append(dict(text=word, start_sample=start, end_sample=end,
                            min_character_posterior=float(np.exp(log_prob[indices, emitted_label].min()))))
        first = last + 2
    return aligned


def control_boundary_shift(spans, prior):
    """Compare only matching words or the outer bounds of an exact integer display."""
    groups = [spoken_target(row['text'].lower()) for row in prior]
    if (not spans or not all(groups)
            or [word['text'].lower() for word in spans] != [word for group in groups for word in group]):
        return None
    offset = largest = 0
    for group, reference in zip(groups, prior, strict=True):
        start = spans[offset]['start_sample']
        offset += len(group)
        end = spans[offset - 1]['end_sample']
        largest = max(largest, abs(start - reference['start_sample']), abs(end - reference['end_sample']))
    return largest * 1000 / RATE


def run(roster, clips, snapshot, output, pin):
    import numpy as np
    from scipy.signal import resample_poly
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    repo, revision = pin['model']
    weights = snapshot / 'model.safetensors'
    if (snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision)
            or not weights.is_file() or sha256(weights) != pin['weight_sha256']):
        raise ValueError('Expected the approved immutable CTC snapshot in the shared cache')
    rows = pinned_rows(roster, pin['roster_sha256'])
    if (Counter(row['cohort'] for row in rows) != pin['cohorts'] or len({row['clip_id'] for row in rows}) != len(rows)
            or any(row['role'] != 'user' or row['same_normalized_words'] is not True
                   or (row['passed'], row['usable_word_clock']) != (row['cohort'] == 'control',) * 2
                   or not re.fullmatch(r'[0-9a-f]{64}', row['clip_id']) for row in rows)):
        raise ValueError('Expected the pinned wording-verified timing failures and passing controls')
    feature_extractor = AutoFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(snapshot, local_files_only=True, use_safetensors=True).cuda().eval()
    vocab = json.loads((snapshot / 'vocab.json').read_bytes())
    stride, receptive = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride, strict=True):
        receptive += (kernel - 1) * stride
        stride *= step
    if (feature_extractor.sampling_rate, stride, receptive, vocab['<pad>']) != (
            MODEL_RATE, 320, 400, model.config.pad_token_id):
        raise ValueError('The CTC vocabulary or sample geometry differs from the probe specification')
    counts = {key: Counter() for key in pin['cohorts']}
    deltas = []

    def results():
        for row in rows:
            stats = counts[row['cohort']]
            stats['clips'] += 1
            pcm, checksum = load_clip(clips / (row['clip_id'] + '.wav'))
            if checksum != row['wav_sha256']:
                raise ValueError('Pinned source waveform changed')
            prompt = spoken_target(row['spoken_text'])
            spans = []
            if prompt:
                audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
                inputs = feature_extractor(resample_poly(audio, 2, 3), sampling_rate=MODEL_RATE,
                                           return_tensors='pt').to(model.device)
                with torch.inference_mode():
                    emissions = model(**inputs).logits[0].float().log_softmax(-1).cpu().numpy()
                spans = align_words(prompt, vocab, emissions, len(audio), stride, receptive)
            stats['alignable_transcript'] += bool(prompt)
            stats['spans_proposed'] += bool(spans)
            if row['cohort'] == 'control' and (shift := control_boundary_shift(spans, row['timing'])) is not None:
                stats['comparable_control'] += 1
                deltas.append(shift)
            yield dict(clip_id=row['clip_id'], wav_sha256=checksum, cohort=row['cohort'], proposed_spans=spans)

    output.mkdir(exist_ok=False)
    path = output / 'proposed.jsonl'
    write_rows(path, results())
    summary = dict(model=pin['model'], roster_sha256=pin['roster_sha256'], proposals_sha256=sha256(path),
                   counts=counts, comparable_control_clip_p95_max_boundary_shift_ms=(
                       sorted(deltas)[ceil(.95 * len(deltas)) - 1] if deltas else None),
                   timing_qualified=False, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
