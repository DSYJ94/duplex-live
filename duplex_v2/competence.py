"""Author a disjoint arithmetic diagnostic for a native local-failure readout."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import random
import re

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import load_clip, spoken_turn, write_rows


def problem(family, rng):
    a, b, c = rng.randrange(7, 40), rng.randrange(4, 17), rng.randrange(2, 20)
    if family == 'distance':
        start = a * 7 + c
        end = start + b * 3 + c
        question = f'A walking route starts at marker {start} and ends at marker {end}. How many markers apart are they?'
        return (start, end), question, end - start
    if family == 'combined-groups':
        question = (f'You have {b} full trays with {a} muffins in each, and another {c} loose muffins. '
                    'How many muffins are there altogether?')
        return (*sorted((a, b)), c), question, a * b + c
    if family == 'changed-inventory':
        removed = a + c
        question = (f'A warehouse received {b} bundles of {a} lamps. It returned {removed} individual lamps. '
                    'How many lamps stayed at the warehouse?')
        return (*sorted((a, b)), removed), question, a * b - removed
    if family == 'time-and-breaks':
        breaks, minutes = b // 3, c
        question = (f'A rehearsal has {b} sessions of {a} minutes each. '
                    f'There are {breaks} breaks of {minutes} minutes each. How many minutes does the whole rehearsal take?')
        return (*sorted((a, b)), *sorted((breaks, minutes))), question, a * b + breaks * minutes
    raise ValueError(f'Unknown arithmetic family {family}')


def normalize_prompt(text):
    return tuple(re.findall(r'[0-9a-z]+', text.casefold()))


def generate(training, holdout, output, settings, train_sha, holdout_sha):
    train = pinned_rows(training, train_sha)
    raw = holdout.read_bytes()
    if sha256(raw).hexdigest() != holdout_sha:
        raise ValueError('Gate B frozen holdout differs at probe authoring')
    holdout_cases = json.loads(raw)['cases']
    forbidden = {normalize_prompt(turn['text']) for scene in train
                 for turn in scene['turns'] if turn['role'] == 'user'}
    forbidden.update(normalize_prompt(case['question']) for case in holdout_cases)

    rng = random.Random(settings['seed'])
    cases = []
    count_per_family = sum(settings['folds'].values())
    for family in ('distance', 'combined-groups', 'changed-inventory', 'time-and-breaks'):
        pool = {}
        for _ in range(count_per_family * 10):
            operands, question, expected = problem(family, rng)
            prompt = f'{question} Please give just the final number.'
            if normalize_prompt(question) in forbidden or normalize_prompt(prompt) in forbidden:
                continue
            key = sha256(json.dumps([family, operands], separators=(',', ':')).encode()).hexdigest()
            pool[key] = (prompt, expected)
            if len(pool) == count_per_family:
                break
        else:
            raise ValueError(f'Could not generate enough disjoint {family} problems')
        roster = sorted(pool.items())
        first = 0
        for fold, length in settings['folds'].items():
            for group, (prompt, expected) in roster[first:first + length]:
                clip = spoken_turn(dict(role='user', text=prompt))
                cases.append(dict(id=f'{family}-{group[:12]}', group=group, family=family, fold=fold,
                                  prompt=prompt, expected_integer=expected, clip_id=clip['clip_id']))
            first += length
    requests = [spoken_turn(dict(role='user', text=row['prompt'])) for row in cases]
    if len({row['clip_id'] for row in requests}) != len(cases):
        raise ValueError('Repeated probe wording across folds')
    output.mkdir(exist_ok=False)
    truth, speech = output / 'cases.jsonl', output / 'speech-requests.jsonl'
    write_rows(truth, cases)
    write_rows(speech, requests)
    result = dict(cases=len(cases), folds=Counter(row['fold'] for row in cases),
                  cases_sha256=sha256(truth.read_bytes()).hexdigest(),
                  requests_sha256=sha256(speech.read_bytes()).hexdigest(),
                  training_source_sha256=train_sha, frozen_holdout_sha256=holdout_sha,
                  scope='single-turn arithmetic; no clarification or tool policy labels',
                  foundation_training_admitted=False, rollout_correctness_labels=0)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def diagnostic_text_cases(plan, quality, settings):
    """Use the exact speech-audited held-out cohort without feeding labels to the model."""
    cases = pinned_rows(plan / 'cases.jsonl', settings['cases_sha256'])
    reviews = pinned_rows(quality, settings['input_audit_sha256'])
    review_by_clip = {row['clip_id']: row for row in reviews}
    if (len(reviews) != len(review_by_clip) or len(cases) != len(reviews)
            or {case['clip_id'] for case in cases} != review_by_clip.keys()):
        raise ValueError('Arithmetic text comparison needs the complete pinned audio audit')
    selected = []
    for case in cases:
        evidence = review_by_clip[case['clip_id']]
        if evidence['role'] != 'user' or evidence['spoken_text'] != case['prompt']:
            raise ValueError('Audited speech differs from the arithmetic prompt')
        if case['fold'] == 'diagnostic' and evidence['passed'] is True:
            if evidence.get('usable_word_clock') is not True:
                raise ValueError('Qualified arithmetic prompt needs a usable word clock')
            selected.append(dict(id=case['id'], route='arithmetic', family=case['family'], question=case['prompt']))
    if not selected:
        raise ValueError('No diagnostic arithmetic prompts qualified for matched replay')
    return selected


def signature(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def probe_inputs(plan, clips, audit, settings, asr_revision, rank, world):
    """Bind each replay input to the approved plan, observed input transcript and PCM."""
    cases = pinned_rows(plan / 'cases.jsonl', settings['cases_sha256'])
    requests = pinned_rows(plan / 'speech-requests.jsonl', settings['requests_sha256'])
    folds = {fold: count * 4 for fold, count in settings['folds'].items()}
    if (not 0 <= rank < world or Counter(r['fold'] for r in cases) != folds
            or len({r['id'] for r in cases}) != len(cases)
            or len({r['group'] for r in cases}) != len(cases)
            or len({r['clip_id'] for r in cases}) != len(cases) or len(requests) != len(cases)):
        raise ValueError('Unexpected probe folds, duplicate case or invalid worker rank')
    if [spoken_turn(dict(role='user', text=row['prompt'])) for row in cases] != requests:
        raise ValueError('Probe speech request does not match the frozen wording')
    audit_summary = json.loads((audit / 'summary.json').read_text())
    audio_manifest = clips / 'clips.jsonl'
    quality = audit / 'quality.jsonl'
    audit_digest = signature(quality)
    words = pinned_rows(quality, audit_digest)
    index = {row['clip_id']: row for row in words}
    rendered = pinned_rows(audio_manifest, audit_summary['rendered_sha256'])
    published = {row['clip_id']: row for row in rendered}
    if (audit_summary['recognizer'] != asr_revision or audit_summary['clips'] != len(cases)
            or len(index) != len(cases) or len(words) != len(index)
            or len(published) != len(cases) or len(rendered) != len(published)
            or set(index) != {row['clip_id'] for row in cases} or index.keys() != published.keys()
            or audit_summary['passed'] != sum(row['passed'] is True for row in words)):
        raise ValueError('Incomplete or mismatched probe speech audit')
    selected, pcm, excluded = [], {}, []
    for case, request in list(zip(cases, requests, strict=True))[rank::world]:
        clip_id = case['clip_id']
        reviewed = index[clip_id]
        if (any(reviewed[key] != value for key, value in request.items())
                or reviewed['wav_sha256'] != published[clip_id]['wav_sha256']):
            raise ValueError(f'Probe audio audit differs for {case["id"]}')
        if reviewed['passed'] is not True:
            excluded.append(dict(id=case['id'], fold=case['fold'], reason='prompt_speech_audit'))
            continue
        audio, digest = load_clip(clips / f'{clip_id}.wav')
        if (digest != reviewed['wav_sha256'] or reviewed.get('usable_word_clock') is not True
                or reviewed.get('same_normalized_words') is not True or not reviewed['timing']):
            raise ValueError(f'Accepted probe audio or word clock changed for {case["id"]}')
        last_word = reviewed['timing'][-1]['end_sample']
        if not 0 < last_word <= len(audio) // 2:
            raise ValueError(f'Invalid final lexical release for {case["id"]}')
        pcm[case['id']] = audio
        selected.append(dict(id=case['id'], fold=case['fold'], group=case['group'],
                             route='answer', last_word_sample=last_word))
    if not selected:
        raise ValueError('No probe cases passed the speech audit on this worker')
    proof = dict(cases_sha256=settings['cases_sha256'], audio_render_sha256=audit_summary['rendered_sha256'],
                 input_audit_sha256=audit_digest, asr_revision=asr_revision, rank=rank, world=world,
                 admitted=dict(Counter(row['fold'] for row in selected)), excluded=excluded)
    return selected, pcm, proof


def eligible_read_point(onset, release_frame, first_signal_frame, native_ret_frames):
    state, emitted = onset['state_frame'], onset['text_emit_frame']
    return bool(type(state) is int and type(emitted) is int and release_frame - 1 <= state <= emitted
                and type(first_signal_frame) is int and state <= first_signal_frame
                and all(state < frame for frame in native_ret_frames))
