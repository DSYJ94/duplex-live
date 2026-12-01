"""Score candidate release decisions using partials received by each microphone frame."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from duplex_v2.ami_endpoint import lexical_features, logistic_coefficients
from duplex_v2.dynamics_policy import features
from duplex_v2.dynamics_reward import interaction_window
from duplex_v2.dynamics_rollout import FRAME, read_microphone, rollout
from duplex_v2.partial_replay import RATE, replay_span


def partial_at(partials, arrivals, observed_us, last_voice_start):
    """Use the latest received hypothesis only if its decoder has reached the voiced frame."""
    index = bisect_right(arrivals, observed_us) - 1
    if index >= 0 and partials[index]['input_samples'] * 3 > last_voice_start * 2:
        return partials[index]['text']
    return ''


def recognition_clock(scene, receipt):
    row = interaction_window(scene)
    origin, end = replay_span(row)
    release = row['window']['turn_onset']
    expected = dict(id=row['id'], timing_id=row['timing_id'], kind=row['kind'],
                    meeting=scene['timing']['meeting'], origin_sample=origin, end_sample=end,
                    release_sample=release)
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError('Recognition receipt does not match the audited scene and clock')
    uploads = receipt.get('upload_us', [])
    partials = receipt.get('partials', [])
    arrivals = [part['arrived_us'] for part in partials]
    counts = [part['input_samples'] for part in partials]
    frames = (end - origin) // FRAME
    if (len(uploads) > frames or uploads != sorted(uploads) or arrivals != sorted(arrivals)
            or counts != sorted(counts)
            or any(not 0 < count <= bisect_right(uploads, arrival) * 1280
                   for count, arrival in zip(counts, arrivals, strict=True))
            or receipt['status'] == 'recognized' and len(uploads) != frames):
        raise ValueError('Recognition receipt has invalid frame coverage or arrival order')
    return origin, uploads, partials, arrivals


def observations(scene, receipt, microphone):
    row = interaction_window(scene)
    origin, uploads, partials, arrivals = recognition_clock(scene, receipt)
    release = row['window']['turn_onset']
    trace = rollout(row, microphone, lambda obs, allowed: 'yield' if 'yield' in allowed else 'wait')
    silent = voice = prior_gap = 0
    times, acoustic, lexical, fresh = [], [], [], []
    for entry in trace['decisions']:
        obs = entry['observation']
        if obs['voice_frames'] > voice:
            prior_gap = max(prior_gap, silent)
        silent, voice = obs['quiet_frames'], obs['voice_frames']
        frame_index = (obs['sample'] - origin) // FRAME - 1
        if ('reply' not in entry['allowed'] or silent > 5 or not 0 <= frame_index < len(uploads)):
            continue
        clock_us = uploads[frame_index]
        voice_start = obs['sample'] - origin - (silent + 1) * FRAME
        text = partial_at(partials, arrivals, clock_us, voice_start)
        times.append(clock_us)
        vector = (*features(obs)[1:], prior_gap / 20)
        acoustic.append(vector)
        lexical.append((*vector, bool(text), *lexical_features(text)))
        fresh.append(bool(text))
    return dict(kind=row['kind'], release_us=(release - origin) * 1_000_000 // RATE, times=np.array(times),
                acoustic=np.array(acoustic), lexical=np.array(lexical), fresh=np.array(fresh, dtype=bool))


def decisions(folds, mode):
    fit = [row for row in folds['fit'] if len(row['times'])]
    x = np.concatenate([row[mode] for row in fit])
    y = np.concatenate([(row['release_us'] <= row['times']) & (row['times'] <= row['release_us'] + 400_000)
                        for row in fit])
    if len(np.unique(y)) != 2:
        raise ValueError('Fit needs examples of both release decisions')
    weights, bias = logistic_coefficients(x, y, .01)
    early = [float(score) for row in folds['dev'] if len(row['times'])
             for score in (row[mode] @ weights + bias)[row['times'] < row['release_us']]]
    if not early:
        raise ValueError('Development scenes must include early-release opportunities')
    threshold = float(np.nextafter(max(early), np.inf))
    metrics = defaultdict(Counter)
    for fold in ('dev', 'test'):
        for row in folds[fold]:
            verdict = 'missing'
            if len(row['times']):
                points = row['times'][(row[mode] @ weights + bias) >= threshold]
                if len(points):
                    offset = points[0] - row['release_us']
                    verdict = 'early' if offset < 0 else 'timely' if offset <= 400_000 else 'late'
            metrics[fold][f"{row['kind']}:{verdict}"] += 1
    return metrics


def score(scenes, receipts):
    cases = [json.loads(line) for line in receipts.read_bytes().splitlines()]
    by_id = {entry['id']: entry for entry in cases}
    rows = [row for line in (scenes / 'audio.jsonl').read_bytes().splitlines()
            if (row := json.loads(line))['timing'] is not None]
    if len(by_id) != len(cases) or len(rows) != len(cases) or {row['id'] for row in rows} != by_id.keys():
        raise ValueError('Scoring needs exactly one receipt per audited timing window')
    status, timing = defaultdict(Counter), defaultdict(Counter)
    folds = defaultdict(list)
    for scene in rows:
        entry = by_id[scene['id']]
        share = int.from_bytes(sha256(f"duplex-dynamics-meeting:{entry['meeting']}".encode()).digest()[:4], 'big')
        fold = 'test' if share % 4 == 0 else 'dev' if share % 4 == 1 else 'fit'
        row = interaction_window(scene)
        obs = observations(scene, entry, read_microphone(scenes, row))
        folds[fold].append(obs)
        status[entry['kind']][entry['status']] += 1
        on_time = (obs['times'] >= obs['release_us']) & (obs['times'] <= obs['release_us'] + 400_000)
        timing[entry['kind']]['scenes'] += 1
        timing[entry['kind']]['fresh_partial_at_timely_reply'] += bool((on_time & obs['fresh']).any())
    report = dict(status=status, candidate_coverage=timing,
                  fold_sizes={name: len(rows) for name, rows in folds.items()}, live_validated=False)
    report['acoustic'] = decisions(folds, 'acoustic')
    report['actual_partials'] = decisions(folds, 'lexical')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = score(args.scenes, args.receipts)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
