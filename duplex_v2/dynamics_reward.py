"""Prepare and score local timing decisions on the admitted scene clock."""
from collections import Counter
import json
from math import exp
from statistics import fmean, pstdev

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import RATE, ami_gap, write_rows
from duplex_v2.retention import file_hash


def interaction_window(scene):
    """Use the actual trimmed speech spans and the AMI gap to set window marks."""
    timing = scene['timing']
    by_turn = {row['turn']: row for row in scene['segments']}
    prior, user, reply = (by_turn.get(index) for index in (1, 2, 3))
    hesitation = timing['kind'] == 'same_speaker_pause'
    if hesitation:
        prior = by_turn.get(0)
    if (len(by_turn) != len(scene['segments']) or not all((prior, user, reply))
            or (prior['role'], user['role'], reply['role']) != (
                'user' if hesitation else 'assistant', 'user', 'assistant')
            or user['start_sample'] - prior['end_sample'] != ami_gap(timing)):
        raise ValueError(f'Unexpected interaction speech order for {scene["id"]}')
    limit = min((segment['start_sample'] for segment in scene['segments']
                 if segment['role'] == 'user' and segment['turn'] > 3), default=scene['samples'])
    start, interrupt, release = prior['start_sample'], user['start_sample'], user['end_sample']
    if not (0 <= start < interrupt < release <= reply['start_sample'] < reply['end_sample'] <= limit
            <= scene['samples'] and prior['end_sample'] <= release):
        raise ValueError(f'Unexpected interaction sample clock for {scene["id"]}')
    window = dict(sample_rate=RATE, samples=limit, turn_onset=release)
    if hesitation:
        window['hold'] = (prior['end_sample'], interrupt)
        prefix_end = prior['end_sample']
    else:
        window['interrupt_at'] = interrupt
        prefix_end = interrupt
    row = dict(id=scene['id'], fold='TRAIN', timing_id=timing['id'], kind=timing['kind'],
               wav=scene['wav'], wav_sha256=scene['wav_sha256'], prefix_end=prefix_end, window=window)
    if not hesitation:
        row['prior_speech'] = (prior['start_sample'], prior['end_sample'])
    return row


def prepare_interaction_windows(aligned, assembled, admission, output, model_pin):
    """Publish dynamics windows for the same corpus used for foreground SFT."""
    receipt = aligned / 'summary.json'
    alignment = json.loads(receipt.read_bytes())
    admitted = json.loads(admission.read_bytes())
    if (admitted.get('schema') != 'duplex-v2-training-admission-v1'
            or admitted.get('training_admitted') is not True or admitted.get('selected_s1') != list(model_pin)
            or admitted.get('alignment_receipt_sha256') != file_hash(receipt)
            or alignment.get('all_word_clocks_present') is not True):
        raise ValueError('Dynamics windows require the admitted foreground alignment')
    sources = pinned_rows(assembled / 'audio.jsonl', alignment['audio_sha256'])
    native = pinned_rows(aligned / 'native-input.jsonl', alignment['native_input_sha256'])
    by_id = {row['id']: row for row in native}
    count = admitted['curriculum_episodes']
    if (not count or len(sources) != count or len(native) != count or len(by_id) != count
            or {row['id'] for row in sources} != by_id.keys()):
        raise ValueError('Dynamics windows require the complete admitted scene inventory')
    windows = []
    for row in sources:
        accepted = by_id[row['id']]
        if accepted['fold'] != 'TRAIN' or any(row[key] != accepted[key] for key in ('wav', 'wav_sha256', 'samples')):
            raise ValueError('Dynamics window audio differs from the admitted TRAIN scene')
        if row['timing'] is not None:
            windows.append(interaction_window(row))
    classes = Counter(row['kind'] for row in windows)
    interaction_count = alignment['coverage_by_category']['interaction']['aligned']
    if (len(windows) != interaction_count or len({row['timing_id'] for row in windows}) != len(windows)
            or classes.keys() != {'same_speaker_pause', 'overlap'}):
        raise ValueError('Dynamics window coverage differs from the admitted interaction scenes')
    output.mkdir(exist_ok=False)
    path = output / 'windows.jsonl'
    write_rows(path, sorted(windows, key=lambda row: row['id']))
    summary = dict(windows=len(windows), by_kind=dict(classes), sample_rate=RATE,
                   alignment_receipt_sha256=file_hash(receipt), admission_sha256=file_hash(admission),
                   windows_sha256=file_hash(path))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def timing_reward(window, speech, settings):
    """Return separate timing terms for a continuation from a fixed dialogue prefix.

    Intervals contain (start, end, kind) in samples. A retired turn is the
    response that was already speaking before the interrupt. Its post-interrupt
    audio is distinct from any new reply after the user releases the floor.
    """
    rate = window['sample_rate']
    limit = window['samples']
    if type(rate) is not int or rate <= 0 or type(limit) is not int or limit <= 0:
        raise ValueError('Invalid dynamics sample clock')
    starts = [window[key] for key in ('turn_onset', 'interrupt_at') if key in window]
    bands = [window[key] for key in ('backchannel', 'hold') if key in window]
    quiet_ack = window.get('quiet_ack', False)
    if (type(quiet_ack) is not bool or (quiet_ack and 'backchannel' in window)
            or not (starts or bands) or any(type(mark) is not int or not 0 <= mark < limit for mark in starts)
            or any(not all(type(mark) is int for mark in (start, end)) or not 0 <= start < end <= limit
                   for start, end in bands)):
        raise ValueError('Invalid dynamics window marks')
    previous_end = 0
    for start, end, kind in speech:
        if (type(start) is not int or type(end) is not int or not previous_end <= start < end <= limit
                or kind not in {'turn', 'backchannel', 'retired'}):
            raise ValueError('Expected ordered, disjoint speech spans on the rollout clock')
        if kind == 'retired' and 'interrupt_at' not in window:
            raise ValueError('Retired speech must refer to the window interruption')
        previous_end = end

    ms = 1000 / rate
    onset = backchannel = yield_penalty = hold_penalty = 0.0
    if 'turn_onset' in window:
        first = next((start for start, _, kind in speech if kind == 'turn'), None)
        if first is not None:
            offset = (first - window['turn_onset']) * ms
            sigma = settings['early_sigma_ms'] if offset < 0 else settings['late_sigma_ms']
            onset = exp(-0.5 * (offset / sigma) ** 2)
    if 'backchannel' in window:
        start, end = window['backchannel']
        for first, _, kind in speech:
            if kind == 'backchannel':
                distance = max(start - first, first - (end - 1), 0) * ms
                backchannel = max(backchannel, exp(-distance / settings['backchannel_decay_ms']))
    elif quiet_ack:
        backchannel = -float(any(kind == 'backchannel' for _, _, kind in speech))
    if 'interrupt_at' in window:
        interruption = window['interrupt_at']
        cutoff = max((end for _, end, kind in speech if kind == 'retired'), default=interruption)
        delay = max(0, cutoff - interruption) * ms
        yield_penalty = min(1.0, max(0.0, delay - settings['yield_grace_ms']) / settings['yield_decay_ms'])
    if 'hold' in window:
        start, end = window['hold']
        hold_penalty = float(any(a < end and b > start and kind == 'turn' for a, b, kind in speech))
    return dict(onset=onset, backchannel=backchannel, yield_penalty=yield_penalty, hold_penalty=hold_penalty)


def score_continuations(window, alternatives, settings):
    """Normalize reward only among continuations from the same reference window."""
    if len(alternatives) < 2:
        raise ValueError('A dynamics rollout group requires at least two continuations')
    factors = [timing_reward(window, speech, settings) for speech in alternatives]
    rewards = [sum(row[key] * weight for key, weight in settings['weights'].items()) for row in factors]
    center, spread = fmean(rewards), pstdev(rewards)
    return [dict(terms=terms, reward=reward, advantage=max(-5.0, min(5.0, (reward - center) / (spread + 1e-6))))
            for terms, reward in zip(factors, rewards, strict=True)]
