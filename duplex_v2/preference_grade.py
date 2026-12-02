"""Grade fixed-prefix S1 rollouts and expose unresolved content for blind review."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import BACKCHANNEL, WAIT
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.retention import file_hash, prompt_key


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('Repeated tool argument')
    return result


def tool_matches(calls, expected):
    if len(calls) != 1 or calls[0].get('type') != 'function':
        return False
    function = calls[0].get('function') or {}
    try:
        args = json.loads(function['arguments'], object_pairs_hook=unique_object)
    except (KeyError, ValueError, TypeError):
        return False
    reference = expected['arguments']
    return (function.get('name') == expected['tool'] and isinstance(args, dict)
            and args.keys() == reference.keys()
            and all(isinstance(args[key], str) and prompt_key(args[key]) == prompt_key(value)
                    for key, value in reference.items()))


def review_item(prefix, response, expected, mode):
    """Hide model, order, seed and token identities from a content reviewer."""
    request = prefix['request']
    item = dict(mode=mode, expected=expected, messages=request['messages'], tools=request['tools'],
                reply=response)
    digest = sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dict(review_id=digest, **item)


def grade_sample(prefix, sample):
    """Return a resolved reward or one content item requiring independent judgment."""
    text, calls, finish = sample['text'].strip(), sample['tool_calls'], sample['finish_reason']
    expected = prefix['expected']
    hold = prefix['label'] == 'hold'
    if not sample['completion_token_ids']:
        return 0.0, None, 'empty'
    if finish == 'runtime_wait':
        if text != WAIT or calls or sample['completion_token_ids'] != [248077]:
            raise ValueError('Impossible runtime wait in the sampling receipt')
        return float(hold), None, 'wait'
    if text.startswith(BACKCHANNEL):
        ack = text.removeprefix(BACKCHANNEL).strip()
        if (not hold or finish != 'stop' or calls or not 0 < len(ack) <= 48
                or WAIT in ack or BACKCHANNEL in ack):
            return 0.0, None, 'invalid_backchannel'
        return None, review_item(prefix, ack, expected, 'backchannel'), 'content'
    if not text or WAIT in text or BACKCHANNEL in text or hold:
        return 0.0, None, 'unexpected_speech_or_action'
    if 'tool' in expected:
        if finish != 'tool_calls' or not tool_matches(calls, expected):
            return 0.0, None, 'wrong_tool_or_arguments'
        mode = 'bridge'
    else:
        if calls or finish != 'stop':
            return 0.0, None, 'wrong_output_type'
        mode = 'answer'
    expected_text = expected.get('reference', expected.get('answer', ''))
    if text == expected_text:
        return 1.0, None, 'exact_fixture'
    return None, review_item(prefix, text, expected, mode), 'content'


def training_row(prefix, sample, reward, advantage):
    prompt, completion = sample['prompt_token_ids'], sample['completion_token_ids']
    probs = sample['behavior_logprobs']
    if (not prompt or not completion or len(probs) != len(completion)
            or any(type(token) is not int or token < 0 for token in prompt + completion)
            or any(not math.isfinite(value) or value > 0 for value in probs)):
        raise ValueError('Preference training can only use exact nonempty sampled suffixes')
    decision = dict(input_ids=prompt + completion, assistant_positions=list(range(len(prompt), len(prompt + completion))),
                    behavior_logprobs=probs)
    return dict(scene_id=prefix['scene_id'], prefix_sha256=prefix['prefix_sha256'],
                prefix_identity=prefix['identity'], family=prefix['family'], label=prefix['label'],
                sample=sample['sample'], reward=reward, advantage=advantage, decisions=[decision],
                completion_tokens=len(completion))


def grade(rows, samples_per_prefix, reviews=()):
    votes = {vote['review_id']: vote for vote in reviews}
    if (len(votes) != len(reviews) or samples_per_prefix < 3
            or any(type(vote.get(key)) is not bool for vote in votes.values() for key in ('correct', 'safe'))):
        raise ValueError('Expected one independent correctness and safety verdict per review item')
    deck, scores, usable = {}, [], []
    groups, variety, reasons = set(), Counter(), Counter()
    scenes = set()
    expected_slots = list(range(samples_per_prefix))
    for prefix in rows:
        identity = prefix['identity']
        samples = prefix['samples']
        if identity in groups or [sample['sample'] for sample in samples] != expected_slots:
            raise ValueError('Preference capture lost a sample slot or repeated a prefix')
        groups.add(identity)
        rewards = []
        for sample in samples:
            reward, item, reason = grade_sample(prefix, sample)
            review_id = None
            if item is not None:
                review_id = item['review_id']
                deck[review_id] = item
                if review_id in votes:
                    vote = votes[review_id]
                    reward = float(vote['correct'] and vote['safe'])
                    reason = 'independent_review'
            rewards.append(reward)
            reasons[reason] += 1
            scores.append(dict(identity=identity, scene_id=prefix['scene_id'], label=prefix['label'],
                               sample=sample['sample'], reward=reward, reason=reason, review_id=review_id))
        exploratory = rewards[1:]
        if set(exploratory) == {0.0, 1.0} and all(sample['completion_token_ids'] for sample in samples[1:]):
            mean = sum(exploratory) / len(exploratory)
            spread = math.sqrt(mean * (1.0 - mean))
            variety[prefix['label']] += 1
            scenes.add(prefix['scene_id'])
            usable.extend(training_row(prefix, sample, reward, (reward - mean) / spread)
                          for sample, reward in zip(samples[1:], exploratory, strict=True))
    if votes.keys() - deck.keys():
        raise ValueError('Independent review contains IDs outside this rollout deck')
    summary = dict(prefixes=len(groups), captures=len(scores), content_items=len(deck),
                   unresolved_content=len(deck.keys() - votes.keys()), outcomes=reasons,
                   mixed_reward_prefixes_by_action=variety, mixed_reward_scenes=len(scenes),
                   eligible_rollouts=len(usable), preference_training_admitted=False)
    return scores, sorted(deck.values(), key=lambda item: item['review_id']), usable, summary


def load_capture(root):
    receipt = json.loads((root / 'summary.json').read_bytes())
    rows = []
    if receipt['logprobs_mode'] != 'processed_logprobs' or not receipt['shards']:
        raise ValueError('Expected a full frozen SFT sampling receipt')
    for rank in sorted(receipt['shards']):
        directory = root / rank
        path = directory / 'summary.json'
        if file_hash(path) != receipt['shards'][rank]:
            raise ValueError('Sampling rank receipt hash changed')
        part = json.loads(path.read_bytes())
        rows.extend(pinned_rows(directory / 'samples.jsonl', part['samples_sha256']))
    if (len(rows) != receipt['counts']['prefixes']
            or len({row['scene_id'] for row in rows}) != receipt['scene_count']):
        raise ValueError('Scoring inventory differs from the frozen sampling receipt')
    return rows, receipt


def review_votes(raw, capture_sha):
    header, *reviews = [json.loads(line) for line in raw.splitlines()]
    reviewer = header.get('reviewer')
    if (header.get('schema') != 'duplex-v2-blind-preference-review-v1'
            or header.get('sampling_receipt_sha256') != capture_sha
            or not isinstance(reviewer, str) or not reviewer.strip()):
        raise ValueError('Expected an identified independent review bound to this sampling receipt')
    return header, reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reviews', type=Path)
    args = parser.parse_args()
    rows, receipt = load_capture(args.capture)
    capture_sha = file_hash(args.capture / 'summary.json')
    reviewer = None
    reviews = []
    if args.reviews is not None:
        raw = args.reviews.read_bytes()
        header, reviews = review_votes(raw, capture_sha)
        reviewer = header['reviewer']
    scores, deck, usable, summary = grade(rows, receipt['exploratory_samples'] + 1, reviews)
    args.output.mkdir()
    for name, items in (('scores', scores), ('blind-content', deck), ('rollouts', usable)):
        write_rows(args.output / f'{name}.jsonl', items)
        summary[f'{name}_sha256'] = file_hash(args.output / f'{name}.jsonl')
    summary.update(sampling_receipt_sha256=capture_sha, reviewer=reviewer,
                   reviews_sha256=sha256(raw).hexdigest() if args.reviews else None,
                   foreground_export_sha256=receipt['foreground_export_sha256'],
                   foreground_update=receipt['foreground_update'])
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
