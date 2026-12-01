"""Train and evaluate one causal timing policy on aligned dialogue and AMI windows."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache, partial
import json
from pathlib import Path
import random

import torch

from duplex_v2.ami_endpoint import lexical_features
from duplex_v2.dynamics_backchannel import backchannel_pairs, pair_windows
from duplex_v2.dynamics_grpo import ACTIONS, action_distribution, sample_group, update
from duplex_v2.dynamics_policy import features
from duplex_v2.dynamics_reward import interaction_window, timing_reward
from duplex_v2.dynamics_rollout import FRAME, fixed_policy, read_microphone, rollout
from duplex_v2.gate_b_audio import RATE
from duplex_v2.partial_replay_score import partial_at, recognition_clock


@lru_cache(maxsize=256)
def lexical(text):
    return bool(text), *lexical_features(text)


def observe(observation, clock=None):
    """Use only a hypothesis that arrived and covers the last voiced frame."""
    text = ''
    if clock is not None:
        origin, uploads, partials, arrivals = clock
        offset = observation['sample'] - origin
        index = offset // FRAME - 1
        if 0 <= index < len(uploads) and observation['voice_frames']:
            voice_start = offset - (observation['quiet_frames'] + 1) * FRAME
            text = partial_at(partials, arrivals, uploads[index], max(0, voice_start))
    return (*features(observation), *lexical(text))


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def corpus(scenes, receipts, pairs, headsets, partition, settings):
    divisions = json.loads(partition.read_bytes())
    rows = [row for row in read_rows(scenes / 'audio.jsonl') if row['timing'] is not None]
    replies = read_rows(receipts)
    by_id = {row['id']: row for row in replies}
    if len(rows) != len(replies) or len(by_id) != len(rows) or {row['id'] for row in rows} != by_id.keys():
        raise ValueError('Joint training needs a recognition receipt for every timing window')
    splits = defaultdict(list)
    for scene in rows:
        row = interaction_window(scene)
        meeting = scene['timing']['meeting']
        fold = divisions[meeting]
        if fold not in ('inner-train', 'inner-dev', 'inner-heldout'):
            raise ValueError('Aligned timing corpus must use its original TRAIN meetings')
        clock = recognition_clock(scene, by_id[row['id']])
        splits[fold].append((row, read_microphone(scenes, row), clock))
    for pair, track in backchannel_pairs(pairs, headsets, settings, partition=divisions):
        fold = divisions[pair['meeting']]
        for row, audio in pair_windows(pair, track, headsets):
            splits[fold].append((row, audio, None))
    return splits


def choose(heads, clock, observation, eligible):
    state = heads.new_tensor(observe(observation, clock))
    legal = torch.tensor([action in eligible for action in ACTIONS], device=state.device)
    return ACTIONS[action_distribution(heads, state, legal).argmax().item()]


def measure(heads, items, settings):
    metrics = defaultdict(Counter)
    scores = defaultdict(Counter)
    for row, audio, clock in items:
        window = row['window']
        policies = {'candidate': partial(choose, heads, clock), 'fixed-quiet': fixed_policy(34, 1)}
        for name, decision in policies.items():
            outcome = rollout(row, audio, decision, decision_start=row['prefix_end'])
            speech = outcome['speech']
            terms = timing_reward(window, speech, settings)
            key = f"{name}/{row['kind']}"
            full = [start for start, _, kind in speech if kind == 'turn']
            acks = [start for start, _, kind in speech if kind == 'backchannel']
            metrics[key].update(cases=1, full_turns=bool(full), acknowledgements=bool(acks),
                                hold_errors=bool(terms['hold_penalty']), late_yield=bool(terms['yield_penalty']))
            if 'turn_onset' in window:
                release = window['turn_onset']
                metrics[key].update(early_reply=bool(full and full[0] < release),
                                    timely_reply=bool(full and release <= full[0] <= release + RATE * 400 // 1000))
            if 'backchannel' in window:
                start, end = window['backchannel']
                metrics[key]['timely_acknowledgement'] += bool(acks and start <= acks[0] < end)
            scores[key].update(terms)
    return dict(counts=metrics, reward_factors=scores)


def fit(splits, reward, *, epochs=2, samples=4, seed=281126):
    torch.set_num_threads(2)
    draws = torch.Generator().manual_seed(seed)
    shuffled = random.Random(seed)
    training = list(splits['inner-train'])
    feature_count = 6 + len(lexical(''))
    heads = torch.nn.Parameter(torch.zeros((3, feature_count), dtype=torch.float64))
    with torch.no_grad():
        heads[:, 0] = heads.new_tensor((-2.4, -2.8, -1.0))
    reference = heads.detach().clone()
    optimiser = torch.optim.Adam([heads], lr=.012)
    counts = Counter()
    for _ in range(epochs):
        shuffled.shuffle(training)
        for start in range(0, len(training), 16):
            behavior = heads.detach().clone()
            groups = [sample_group(row, audio, behavior, reward, samples=samples, rng=draws,
                                   observe=partial(observe, clock=clock)) for row, audio, clock in training[start:start + 16]]
            variation = sum(len({item['reward'] for item in group}) > 1 for group in groups)
            counts.update(windows=len(groups), groups_with_reward_variation=variation,
                          sampled_continuations=samples * len(groups))
            if variation:
                for _ in range(2):
                    update(heads, reference, groups, optimiser)
                    counts['optimizer_updates'] += 1
    if not counts['optimizer_updates']:
        raise ValueError('No timing update had a learnable group')
    return heads.detach(), reference, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scenes', 'receipts', 'pairs', 'headsets', 'partition', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 8 or args.output.exists():
        parser.error('Use a new output path and one to eight epochs')
    settings = json.loads(Path(__file__).with_name('sprint.yaml').read_bytes())
    splits = corpus(args.scenes, args.receipts, args.pairs, args.headsets, args.partition, settings)
    if set(splits) != {'inner-train', 'inner-dev', 'inner-heldout', 'external-dev', 'external-heldout'}:
        raise ValueError('Joint training requires the full participant-disjoint partition')
    reward = settings['dynamics_reward']
    heads, reference, counts = fit(splits, reward, epochs=args.epochs)
    result = dict(actions=ACTIONS, coefficients=heads.tolist(), reference=reference.tolist(), training=counts,
                  windows_by_fold={key: Counter(row['kind'] for row, _, _ in items) for key, items in splits.items()},
                  evaluations={name: measure(heads, items, reward) for name, items in splits.items()
                               if name != 'inner-train'},
                  ami_backchannel_asr=False, live_validated=False)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
