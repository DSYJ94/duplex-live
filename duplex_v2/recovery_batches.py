"""Build completion-only policy training rows from scored resumed rollouts."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.recovery_grade import grade
from duplex_v2.recovery_sampling import EXPLORATION


def sampled_decision(generation):
    request, choice = generation['request'], generation['choice']
    if any(request.get(key) != value for key, value in EXPLORATION.items()):
        raise ValueError('The captured decision does not match the exploration policy')
    prompt, completion = generation['prompt_token_ids'], choice['token_ids']
    logprobs = (choice.get('logprobs') or {}).get('content')
    if (not prompt or not completion or not isinstance(logprobs, list) or len(logprobs) != len(completion)
            or any(type(token) is not int or token < 0 for token in prompt + completion)):
        raise ValueError('Expected the exact prompt, completion and behavior log probabilities')
    if any(item['token'] != f'token_id:{token}' or not math.isfinite(item['logprob']) or item['logprob'] > 0
           for item, token in zip(logprobs, completion, strict=True)):
        raise ValueError('A behavior log probability is missing or belongs to a different token')
    return dict(input_ids=prompt + completion, assistant_positions=list(range(len(prompt), len(prompt + completion))),
                behavior_logprobs=[item['logprob'] for item in logprobs])


def build(rows, *, prefix_count, samples_per_prefix, reviews=()):
    scores, _, _ = grade(rows, prefix_count=prefix_count, samples_per_prefix=samples_per_prefix, reviews=reviews)
    def identity(row):
        return row['scene_id'], row['prefix_sha256'], row['sample']

    rollouts = {identity(row): row for row in rows}
    groups = defaultdict(list)
    for score in scores:
        if score['sample']:
            groups[identity(score)[:2]].append(score)

    output, counts = [], Counter()
    for (scene, prefix), group in sorted(groups.items()):
        rewards = {sample['reward'] for sample in group}
        if rewards != {0.0, 1.0}:
            counts['unresolved_groups' if None in rewards else 'constant_reward_groups'] += 1
            continue
        mean = sum(sample['reward'] for sample in group) / len(group)
        scale = math.sqrt(mean * (1.0 - mean))
        counts['mixed_reward_groups'] += 1
        for result in group:
            sample = rollouts[identity(result)]
            decisions = [sampled_decision(generation) for generation in sample['generations']]
            if not decisions:
                raise ValueError('Every eligible continuation must contain actual sampled tokens')
            count = sum(len(decision['assistant_positions']) for decision in decisions)
            advantage = (result['reward'] - mean) / scale
            output.append(dict(scene_id=scene, prefix_sha256=prefix, sample=result['sample'],
                               failure=result['original_failure'], reward=result['reward'], advantage=advantage,
                               decisions=decisions, completion_tokens=count))
    return output, dict(eligible_rollouts=len(output), sampled_groups=len(groups), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reviews', type=Path)
    args = parser.parse_args()
    source = json.loads((args.samples / 'summary.json').read_bytes())
    if source.get('logprobs_mode') != 'processed_logprobs':
        raise ValueError('Expected behavior log probabilities from the served sampling policy')
    rows = pinned_rows(args.samples / 'continuations.jsonl', source['continuations_sha256'])
    reviews = [json.loads(line) for line in args.reviews.read_bytes().splitlines()] if args.reviews else []
    batches, summary = build(rows, prefix_count=source['prefixes'], samples_per_prefix=source['samples_per_prefix'],
                             reviews=reviews)
    summary.update(continuations_sha256=source['continuations_sha256'],
                   foreground_export_sha256=source['foreground_export_sha256'],
                   optimizer_updates=0, temperature=EXPLORATION['temperature'])
    args.output.mkdir()
    write_rows(args.output / 'rollouts.jsonl', batches)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
