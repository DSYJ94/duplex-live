"""Finish a frozen arithmetic score using reviewed answers the parser could not score."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2.competence_grade import UNITS


def review(score, capture, output, ratings=None):
    raw = (capture / 'text-stream.json').read_bytes()
    report = json.loads(score.read_bytes())
    strict = report['rows']
    replies = json.loads(raw)
    by_id = {reply['id']: reply for reply in replies}
    statuses = {'correct', 'wrong', 'no_answer', 'unscored'}
    if (report['qwen_result_sha256'] != sha256(raw).hexdigest()
            or report['cases'] != 94 or len(strict) != 94 or len(replies) != 94
            or len(by_id) != 94 or {row['id'] for row in strict} != by_id.keys()
            or any(row['qwen_status'] not in statuses or row['family'] != by_id[row['id']]['family']
                   for row in strict)):
        raise ValueError('Expected the complete strict arithmetic score and its exact frozen capture')

    ambiguous = {row['id'] for row in strict if row['qwen_status'] == 'unscored'}
    deck = []
    lookup = {}
    for identity in sorted(ambiguous):
        reply = by_id[identity]
        # Keep expected answers and the checkpoint identity out of the review.
        content = dict(question=reply['question'], reply=reply['text'], unit=UNITS[reply['family']])
        key = sha256(json.dumps((identity, content), sort_keys=True).encode()).hexdigest()[:24]
        lookup[key] = identity
        deck.append(dict(id=key, **content))
    deck_bytes = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in deck).encode()
    if ratings is None:
        with output.open('xb') as stream:
            stream.write(deck_bytes)
        return

    header, *entries = [json.loads(line) for line in ratings.read_bytes().splitlines()]
    values = {row['id']: row['integer'] for row in entries}
    if (not isinstance(header.get('reviewer'), str) or not header['reviewer'].strip()
            or header.get('blind_deck_sha256') != sha256(deck_bytes).hexdigest()
            or len(values) != len(entries) or values.keys() != lookup.keys()
            or any(type(value) is not int and value is not None for value in values.values())):
        raise ValueError('Review must give one final integer or null for each unresolved reply')
    review_by_id = {lookup[key]: value for key, value in values.items()}
    correct = 0
    families = defaultdict(Counter)
    for row in strict:
        if row['id'] in review_by_id:
            value = review_by_id[row['id']]
            row.update(qwen_strict_status='unscored', qwen_integer=value,
                       qwen_status='correct' if value == row['expected_integer'] else 'wrong')
        status = row['qwen_status']
        families[f"qwen/{row['family']}"][status] += 1
        correct += status == 'correct'
    report['by_family'].update(families)
    report.update(reviewed_replies=len(values), reviewer=header['reviewer'],
                  reviewed_correct=correct, passes_sft_target=correct >= 80)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('score', 'capture', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--ratings', type=Path)
    args = parser.parse_args()
    review(args.score, args.capture, args.output, args.ratings)
