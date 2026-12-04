"""Verify graded S1 rollouts and seal the exact adapter-only optimisation inputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.preference_grade import grade, load_capture, review_votes
from duplex_v2.retention import file_hash


SCHEMA = 'duplex-v2-preference-admission-v2'
REQUIRED_VARIATION = {'hold', 'completed_turn', 'pivot', 'clarify', 'delegate', 'pending_chatter', 'redirect', 'cancel'}


def variation_kind(prefix):
    label = prefix['label']
    if label == 'answer':
        if prefix['lane'] == 'timing':
            return 'completed_turn'
        if {tool['function']['name'] for tool in prefix['request']['tools']} == {'replace_lookup', 'cancel_lookup'}:
            return 'pending_chatter'
    return label


def seal(capture, graded, reviews):
    """Require real complete, independently graded reward variation before training."""
    captured, basis = load_capture(capture)
    report_path = graded / 'summary.json'
    report_raw = report_path.read_bytes()
    report = json.loads(report_raw)
    capture_sha = file_hash(capture / 'summary.json')
    votes_raw = reviews.read_bytes()
    votes_sha = sha256(votes_raw).hexdigest()
    header, votes = review_votes(votes_raw, capture_sha)
    if (report.get('sampling_receipt_sha256') != capture_sha or report.get('reviews_sha256') != votes_sha
            or report.get('reviewer') != header['reviewer']
            or header.get('deck_sha256') != report.get('blind-content_sha256')
            or not 1000 <= basis['scene_count'] <= 1500
            or any(report[key] != basis[key] for key in ('foreground_export_sha256', 'foreground_update'))):
        raise ValueError('Expected independently reviewed rollouts for the full frozen challenge roster')
    scores, deck, rollouts, summary = grade(captured, basis['exploratory_samples'] + 1, votes)
    for name, expected in (('scores', scores), ('blind-content', deck), ('rollouts', rollouts)):
        if pinned_rows(graded / f'{name}.jsonl', report[f'{name}_sha256']) != expected:
            raise ValueError(f'Published {name} differs from the evidence-derived preference grades')
    if any(report.get(key) != value for key, value in summary.items()):
        raise ValueError('Published preference totals differ from the evidence-derived grades')
    groups = {row['prefix_identity'] for row in rollouts}
    rewards_by_identity = defaultdict(list)
    for row in scores:
        rewards_by_identity[row['identity']].append(row['reward'])
    samples_per_prefix = basis['exploratory_samples'] + 1
    sampled_by_kind, passing_by_kind = Counter(), Counter()
    coverage, scenes = Counter(), set()
    for prefix in captured:
        kind = variation_kind(prefix)
        sampled_by_kind[kind] += 1
        rewards = rewards_by_identity[prefix['identity']]
        if len(rewards) == samples_per_prefix and all(reward == 1.0 for reward in rewards):
            passing_by_kind[kind] += 1
        if prefix['identity'] not in groups:
            continue
        coverage[kind] += 1
        scenes.add(prefix['scene_id'])
    saturated_passing = {
        kind: count for kind, count in sampled_by_kind.items()
        if kind not in coverage and count > 0 and passing_by_kind[kind] == count
    }
    if not groups or not REQUIRED_VARIATION <= (coverage.keys() | saturated_passing.keys()):
        missing = sorted(REQUIRED_VARIATION - (coverage.keys() | saturated_passing.keys()))
        raise ValueError(f'No verified sampled reward variation for {", ".join(missing)}')
    return dict(schema=SCHEMA, preference_training_admitted=True, graded_sha256=sha256(report_raw).hexdigest(),
                reviews_sha256=votes_sha, blind_deck_sha256=header['deck_sha256'],
                sampling_receipt_sha256=capture_sha, rollouts_sha256=report['rollouts_sha256'],
                foreground_export_sha256=basis['foreground_export_sha256'],
                foreground_update=basis['foreground_update'], source_scenes=basis['scene_count'],
                mixed_reward_scenes=len(scenes), mixed_reward_coverage=coverage,
                saturated_passing_coverage=saturated_passing,
                eligible_rollouts=len(rollouts), mixed_reward_prefixes=len(groups))


def admitted_inputs(graded, admission, anchor):
    source = json.loads(admission.read_bytes())
    graded_path = graded / 'summary.json'
    report_raw = graded_path.read_bytes()
    report = json.loads(report_raw)
    mixed = {key for key, count in source['mixed_reward_coverage'].items() if type(count) is int and count > 0}
    saturated_raw = source.get('saturated_passing_coverage', {})
    saturated_ok = (isinstance(saturated_raw, dict)
                    and all(type(count) is int and count > 0 for count in saturated_raw.values()))
    if (source.get('schema') != SCHEMA or source.get('preference_training_admitted') is not True
            or source.get('graded_sha256') != sha256(report_raw).hexdigest()
            or source['reviews_sha256'] != report['reviews_sha256']
            or source['blind_deck_sha256'] != report['blind-content_sha256']
            or source['rollouts_sha256'] != report['rollouts_sha256']
            or any(source.get(key) != value for key, value in anchor.items())
            or not 1000 <= source['source_scenes'] <= 1500
            or not saturated_ok or not mixed or bool(mixed & set(saturated_raw))
            or not REQUIRED_VARIATION <= (mixed | set(saturated_raw))):
        raise ValueError('Preference run requires the exact admitted groups and frozen SFT reference')
    rows = pinned_rows(graded / 'rollouts.jsonl', source['rollouts_sha256'])
    if len(rows) != source['eligible_rollouts'] or not rows:
        raise ValueError('Admitted preference rollout count does not match its source')
    return rows, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'graded', 'reviews', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    receipt = seal(args.capture, args.graded, args.reviews)
    with args.output.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
