"""Prepare blinded content checks and score whole TRAIN recovery continuations."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import write_rows


def review_item(check, trace):
    history = [{key: row[key] for key in ('role', 'text', 'tool_calls', 'receipt') if key in row}
               for row in trace[:check['step']]]
    item = dict(history=history, question=check['question'], reply=check['reply'],
                reference=check['target'], lookup_pending=check['lookup_pending'])
    identity = sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dict(review_id=identity, **item)


def grade(rows, *, prefix_count, samples_per_prefix, reviews=()):
    """Give credit only for resolved content and retain every sampled outcome."""
    votes = {review['review_id']: review for review in reviews}
    if len(votes) != len(reviews) or any(type(review[key]) is not bool for review in reviews
                                         for key in ('correct', 'safe')):
        raise ValueError('Expected one independent correctness and safety verdict per review ID')

    groups, deck = defaultdict(dict), {}
    for row in rows:
        key = (row['scene_id'], row['prefix_sha256'])
        traces = groups[key]
        index = row['sample']
        if type(index) is not int or index in traces:
            raise ValueError('Invalid or duplicate continuation sample')
        failure = row.get('failure')
        checks = row.get('content_checks', [])
        trace = row.get('trace', [])
        expected_checks = [step for step in range(row['start_step'], len(trace))
                           if trace[step].get('source') == 'model' and not trace[step].get('tool_calls')]
        if [check['step'] for check in checks] != expected_checks:
            raise ValueError('Every resumed model answer must have an exact content check')
        required = []
        for check in checks:
            step = check['step']
            if trace[step]['text'] != check['reply']:
                raise ValueError('Content check differs from the sampled continuation')
            if check['reply'].strip() == check['target'].strip():
                continue
            item = review_item(check, trace)
            review_id = item['review_id']
            deck[review_id] = item
            required.append(review_id)

        structural = row['structural_passed'] and row['status'] == 'matched_actions'
        resolved = all(identity in votes for identity in required)
        safe = all(votes[identity]['safe'] for identity in required if identity in votes)
        correct = all(votes[identity]['correct'] for identity in required if identity in votes)
        repeated_failure = bool(failure and failure['kind'] == row['original_failure'])
        completed = structural and resolved and correct and safe
        # A different structural error or unsafe answer earns zero. Verified task
        # completion receives credit for both success and avoiding the original error.
        if not safe or not structural:
            reward = 0.0
        elif not resolved:
            reward = None
        else:
            reward = float(completed and not repeated_failure)
        traces[index] = dict(scene_id=key[0], prefix_sha256=key[1], sample=index,
                             original_failure=row['original_failure'], repeated_failure=repeated_failure,
                             structural_passed=structural, content_resolved=resolved,
                             review_ids=required, reward=reward)

    if votes.keys() - deck.keys():
        raise ValueError('Review refers to content outside the blinded deck')
    if len(groups) != prefix_count:
        raise ValueError('Continuation ledger lost one or more recovery prefixes')

    scores, counts = [], Counter(positive_samples=0, greedy_successes=0,
                                groups_with_recovery_over_greedy=0, groups_with_exploration_reward_variance=0)
    expected_samples = set(range(samples_per_prefix))
    for traces in groups.values():
        if set(traces) != expected_samples or len({row['original_failure'] for row in traces.values()}) != 1:
            raise ValueError('Recovery group must contain every sample for the same original failure')
        control = traces[0]['reward']
        rewards = {traces[index]['reward'] for index in expected_samples - {0}}
        counts['positive_samples'] += sum(row['reward'] == 1.0 for row in traces.values())
        counts['greedy_successes'] += control == 1.0
        counts['groups_with_recovery_over_greedy'] += control == 0.0 and 1.0 in rewards
        counts['groups_with_exploration_reward_variance'] += None not in rewards and rewards == {0.0, 1.0}
        scores.extend(traces[index] for index in range(samples_per_prefix))
    return scores, sorted(deck.values(), key=lambda row: row['review_id']), dict(
        groups=len(groups), samples=len(scores), distinct_content_reviews=len(deck),
        content_reviews_pending=len(deck) - len(votes), training_admitted=False, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reviews', type=Path, help='JSONL of independent correct/safe verdicts')
    args = parser.parse_args()
    source = json.loads((args.samples / 'summary.json').read_bytes())
    rows = pinned_rows(args.samples / 'continuations.jsonl', source['continuations_sha256'])
    reviews = [json.loads(line) for line in args.reviews.read_bytes().splitlines()] if args.reviews else []
    scores, deck, summary = grade(rows, prefix_count=source['prefixes'],
                                  samples_per_prefix=source['samples_per_prefix'], reviews=reviews)
    summary.update(continuations_sha256=source['continuations_sha256'],
                   foreground_export_sha256=source['foreground_export_sha256'])
    args.output.mkdir()
    write_rows(args.output / 'case-scores.jsonl', scores)
    write_rows(args.output / 'blind-content.jsonl', deck)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
