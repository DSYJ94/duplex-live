"""Find recurring verified training failures and preserve their observed prefixes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.sft_data import project_scene, projection_contract


FAILURES = frozenset({
    'wrong_local_answer', 'missed_clarification', 'false_dispatch', 'missed_dispatch',
    'wrong_redirect', 'missed_cancellation', 'premature_speech', 'pre_receipt_claim', 'stale_receipt',
})
MISSING_ACTION = {
    'lookup_record': 'missed_dispatch', 'replace_lookup': 'wrong_redirect', 'cancel_lookup': 'missed_cancellation',
}


def tool_calls(turn):
    calls = turn.get('tool_calls', [])
    if (not isinstance(calls, list) or len(calls) > 1
            or any(call['type'] != 'function'
                   or call['function']['name'] not in MISSING_ACTION
                   or set(call['function']['arguments']) != {'project', 'field'}
                   or any(not isinstance(value, str) or not value.strip()
                          for value in call['function']['arguments'].values()) for call in calls)):
        raise ValueError('Expected a normalized single foreground tool decision')
    return [call['function'] for call in calls]


def first_action_failure(expected, trace):
    """Grade structured action mismatches only while user and receipt history still match."""
    for step, (reference, actual) in enumerate(zip(expected, trace)):
        role = reference['role']
        if role != actual['role']:
            return None, 'diverged_context'
        if role == 'user' and reference['content'] != actual['text']:
            return None, 'diverged_context'
        if role == 'tool' and json.loads(reference['content']) != actual['receipt']:
            return None, 'diverged_context'
        if role == 'assistant':
            wanted, observed = tool_calls(reference), tool_calls(actual)
            if wanted != observed:
                kind = 'false_dispatch' if not wanted else MISSING_ACTION[wanted[0]['name']]
                return dict(step=step, kind=kind), 'labelled'
    if len(expected) != len(trace):
        return None, 'incomplete_or_extra_trace'
    return None, 'matched_actions'


def label_actions(scenes_path, scenes_sha, rollouts_path, rollouts_sha, output):
    """Create recovery labels from observed normalized calls and authoritative TRAIN receipts."""
    scenes = pinned_rows(scenes_path, scenes_sha)
    by_id = {scene['id']: scene for scene in scenes}
    if len(by_id) != len(scenes) or any(scene['fold'] != 'train' for scene in scenes):
        raise ValueError('Action labels require a unique TRAIN scene roster')
    rollouts = pinned_rows(rollouts_path, rollouts_sha)
    if not rollouts or len({row['id'] for row in rollouts}) != len(rollouts):
        raise ValueError('Action labels require distinct observed rollouts')
    system, _ = projection_contract()
    labelled, outcomes = [], Counter()
    for row in rollouts:
        if row['scene_id'] not in by_id or row['fold'] != 'train':
            raise ValueError('Observed rollout is outside the TRAIN roster')
        expected = project_scene(by_id[row['scene_id']], system)['messages'][1:]
        trace = row['trace']
        finding, status = first_action_failure(expected, trace)
        outcomes[finding['kind'] if finding is not None else status] += 1
        if finding is not None:
            # Recovery uses the observed prefix. Discard anything recorded after the mistake.
            labelled.append(dict(row, trace=trace[:finding['step'] + 1], first_failure=finding))
    output.mkdir(exist_ok=False)
    path = output / 'labelled.jsonl'
    write_rows(path, labelled)
    receipt = dict(scenes_sha256=scenes_sha, source_rollouts_sha256=rollouts_sha,
                   rollouts_sha256=sha256(path.read_bytes()).hexdigest(), labelled=len(labelled),
                   outcomes=dict(outcomes))
    (output / 'summary.json').write_text(json.dumps(receipt, sort_keys=True) + '\n')


def select_prefixes(scenes_path, scenes_sha, rollouts_path, rollouts_sha, output, settings):
    """Select the prefix before the first verified error, using TRAIN rollouts only."""
    scenes = pinned_rows(scenes_path, scenes_sha)
    by_id = {scene['id']: scene for scene in scenes}
    if len(by_id) != len(scenes) or any(scene['fold'] != 'train' for scene in scenes):
        raise ValueError('Recovery prefixes require a unique TRAIN scene roster')
    rollouts = pinned_rows(rollouts_path, rollouts_sha)
    if not rollouts or len({row['id'] for row in rollouts}) != len(rollouts):
        raise ValueError('Recovery prefixes require distinct observed rollouts')

    found = defaultdict(list)
    identities = defaultdict(set)
    outcomes = Counter()
    for row in rollouts:
        scene_id = row['scene_id']
        if scene_id not in by_id or row['fold'] != 'train':
            raise ValueError('Observed rollout is outside the TRAIN roster')
        trace = row['trace']
        scripted = [turn['text'] for turn in by_id[scene_id]['turns'] if turn['role'] == 'user']
        heard = [turn['text'] for turn in trace if turn['role'] == 'user']
        if not heard or heard != scripted[:len(heard)]:
            raise ValueError('Rollout user turns do not match the pinned TRAIN scene')
        finding = row['first_failure']
        if finding is None:
            outcomes['no_verified_failure'] += 1
            continue
        step, kind = finding['step'], finding['kind']
        if (type(step) is not int or not 0 < step < len(trace) or kind not in FAILURES
                or trace[step]['role'] != 'assistant'):
            raise ValueError('Failure must identify an observed assistant action after a nonempty prefix')
        observed = trace[:step]
        digest = sha256(json.dumps(observed, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        outcomes[kind] += 1
        if digest in identities[kind]:
            continue
        identities[kind].add(digest)
        found[kind].append(dict(scene_id=scene_id, rollout_id=row['id'], step=step, failure=kind,
                                prefix_sha256=digest, prefix=observed))

    covered = {kind: len({row['scene_id'] for row in examples}) for kind, examples in found.items()}
    recurring = sorted(kind for kind, count in covered.items()
                       if count >= settings['min_distinct_scenes_per_failure'])
    selected = [row for kind in recurring for row in sorted(found[kind], key=lambda row: row['prefix_sha256'])]
    output.mkdir(exist_ok=False)
    path = output / 'prefixes.jsonl'
    write_rows(path, selected)
    receipt = dict(scenes_sha256=scenes_sha, rollouts_sha256=rollouts_sha,
                   verified_failure_counts=dict(outcomes), distinct_prefix_scenes=covered, recurring=recurring,
                   prefixes=len(selected), prefixes_sha256=sha256(path.read_bytes()).hexdigest())
    (output / 'summary.json').write_text(json.dumps(receipt, sort_keys=True) + '\n')
