"""Fit and evaluate a small causal speech-timing preference policy offline."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import log1p
from pathlib import Path

from duplex_v2.dynamics_reward import interaction_window, timing_reward
from duplex_v2.dynamics_rollout import read_microphone, rollout


def features(observation):
    quiet, spoken, overlap = (log1p(observation[name]) for name in ('quiet_frames', 'voice_frames', 'overlap_frames'))
    peak = log1p(1000 * observation['peak_rms'])
    return (1.0, quiet, spoken, overlap, peak, quiet * spoken)


def preferences(alternatives):
    """Compare actions only at the first divergence from an identical causal state."""
    pairs = []
    for left, right in combinations(alternatives, 2):
        difference = left['reward'] - right['reward']
        if abs(difference) < .01:
            continue
        for first, second in zip(left['decisions'], right['decisions']):
            if first['observation'] != second['observation'] or first['allowed'] != second['allowed']:
                raise ValueError('Compared actions must share a causal state before divergence')
            if first['action'] != second['action']:
                if len(first['allowed']) != 2 or first['allowed'][0] != 'wait':
                    raise ValueError('Expected a single eligible timing action against waiting')
                action = first['allowed'][1]
                preferred = first['action'] if difference > 0 else second['action']
                pairs.append((action, features(first['observation']), int(preferred == action), abs(difference)))
                break
    mass = sum(pair[3] for pair in pairs)
    return [(action, state, label, weight / mass) for action, state, label, weight in pairs]


def fit(scene_pairs):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    by_action = defaultdict(list)
    for pairs in scene_pairs:
        for action, state, label, weight in pairs:
            by_action[action].append((state, label, weight))
    heads = {}
    for action, rows in by_action.items():
        states, targets, weights = map(np.asarray, zip(*rows, strict=True))
        if len(set(targets)) < 2:
            continue
        weights = weights / weights.sum()

        def objective(coefs):
            logits = states @ coefs
            loss = weights @ (np.logaddexp(0, logits) - targets * logits) + .005 * (coefs @ coefs)
            gradient = states.T @ (weights * (expit(logits) - targets)) + .01 * coefs
            return loss, gradient

        result = minimize(objective, np.zeros(states.shape[1]), jac=True, method='L-BFGS-B')
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError('Timing preference optimization did not converge')
        heads[action] = result.x.tolist()
    return heads


def choose(heads, observation, allowed):
    action = allowed[-1]
    coefs = heads.get(action)
    if coefs and sum(value * weight for value, weight in zip(features(observation), coefs, strict=True)) > 0:
        return action
    return 'wait'


def fit_and_score(scenes, trajectories, output, settings):
    source = scenes / 'audio.jsonl'
    windows = {row['id']: row for line in source.read_bytes().splitlines()
               if (row := json.loads(line))['timing'] is not None}
    captured = [json.loads(line) for line in trajectories.read_bytes().splitlines()]
    if {row['id'] for row in captured} != windows.keys() or len(captured) != len(windows):
        raise ValueError('Timing preferences must cover every assembled interaction scene exactly once')

    def meeting(row):
        return windows[row['id']]['timing']['meeting']

    def holdout(name):
        return int.from_bytes(sha256(f'duplex-dynamics-meeting:{name}'.encode()).digest()[:4], 'big') % 4 == 0

    train, test = [], []
    for row in captured:
        if row['timing_id'] != windows[row['id']]['timing']['id']:
            raise ValueError('Timing rollout does not match the assembled AMI scene')
        (test if holdout(meeting(row)) else train).append(row)
    if any({row['kind'] for row in fold} != {'same_speaker_pause', 'overlap'} for fold in (train, test)):
        raise ValueError('Both meeting-disjoint folds must include overlaps and hesitations')
    heads = fit([preferences(row['alternatives']) for row in train])
    if 'reply' not in heads:
        raise ValueError('Training pairs lack both outcomes for deciding when to reply')

    metrics = defaultdict(Counter)
    candidate = lambda observation, allowed: choose(heads, observation, allowed)
    for example in test:
        row = interaction_window(windows[example['id']])
        audio = read_microphone(scenes, row)
        options = {'learned': rollout(row, audio, candidate)['speech']}
        options.update({f'fixed-{quiet}-{overlap}': variant['speech'] for variant in example['alternatives']
                        for quiet, overlap in [variant['policy']]})
        for name, speech in options.items():
            terms = timing_reward(row['window'], speech, settings)
            onset = next((start for start, _, kind in speech if kind == 'turn'), None)
            release = row['window']['turn_onset']
            metrics[name].update(dict(cases=1, no_reply=onset is None, early_reply=onset is not None and onset < release,
                                      reply_within_400ms=onset is not None and release <= onset <= release + 9600,
                                      hold_errors=bool(terms['hold_penalty']), late_yield=bool(terms['yield_penalty']),
                                      reward=sum(terms[key] * weight for key, weight in settings['weights'].items())))
    summary = dict(train_scenes=len(train), test_scenes=len(test),
                   train_meetings=len({meeting(row) for row in train}),
                   test_meetings=len({meeting(row) for row in test}),
                   test_cases_by_kind=dict(Counter(row['kind'] for row in test)),
                   heads=heads, scores=metrics, live_validated=False)
    with output.open('x') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    return summary


if __name__ == '__main__':
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scenes', 'trajectories', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(fit_and_score(args.scenes, args.trajectories, args.output, CONFIG['dynamics_reward'])), flush=True)
