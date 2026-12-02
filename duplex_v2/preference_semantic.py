"""Project audited dialogue states into fixed-prefix S1 preference requests."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import PROBE_PAUSE_MS, receipt_text, request_sha256, turn_request
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.retention import file_hash


def dialogue(scene):
    if 'turns' in scene:
        return scene['turns']
    segments = {segment['turn']: segment for segment in scene['segments']}
    turns = []
    for event in scene['events']:
        if event['role'] in {'user', 'assistant'}:
            segment = segments[event['turn']]
            if segment['role'] != event['role']:
                raise ValueError('Audited scene and speech disagree on the role')
            event = dict(event, text=segment['spoken_text'])
        turns.append(event)
    return turns


def semantic_requests(candidate):
    """Use only earlier committed user turns, speech and current task state."""
    scene = candidate['scene']
    history = deque(maxlen=8)
    pending = None
    current = None
    verified = None
    for step, event in enumerate(dialogue(scene)):
        role = event['role']
        if role == 'user':
            current = event['text']
            continue
        if role == 'tool':
            receipt = event['receipt']
            if receipt.get('cancelled') is True:
                continue
            receipt = receipt.get('lookup', receipt)
            if not pending or receipt.get('project') != pending['project'] or receipt.get('field') != pending['field']:
                raise ValueError(f"Receipt does not match the pending lookup in {scene['id']}")
            status = 'verified' if receipt.get('executed') is True else 'unavailable'
            value = receipt['value'] if status == 'verified' else ''
            verified = dict(task=f"{pending['field']} of {pending['project']}", status=status, value=value)
            pending = None
            continue
        if role != 'assistant':
            raise ValueError('Unsupported preference turn')

        action = event['action']
        marker = f"{pending['field']} of {pending['project']}" if pending else None
        options = dict(pause_ms=PROBE_PAUSE_MS, history=list(history),
                       state='register_pending' if pending else 'idle', pending=marker)
        expected = dict(action=action, reference=event['text'])
        if action in {'readout', 'unavailable'}:
            status = 'verified' if action == 'readout' else 'unavailable'
            if current is not None or not verified or verified['status'] != status:
                raise ValueError(f"Receipt readout lacks its verified state in {scene['id']}")
            text = receipt_text(verified)
            expected['receipt'] = verified
            verified = None
            options.update(state='receipt', pending=None)
        else:
            if current is None:
                raise ValueError(f"Expected a user turn before preference decision {scene['id']}:{step}")
            text = current
            current = None
            history.append(dict(role='user', content=text))
            if action in {'delegate', 'redirect', 'cancel'}:
                name = {'delegate': 'lookup_record', 'redirect': 'replace_lookup', 'cancel': 'cancel_lookup'}[action]
                if event['call']['tool'] != name or (action == 'delegate') != (pending is None):
                    raise ValueError(f"Unexpected tool transition in {scene['id']}:{step}")
                source = pending if action == 'cancel' else event['call']
                arguments = {key: source[key] for key in ('project', 'field')}
                expected.update(tool=name, arguments=arguments, requires_spoken_bridge=True)
                pending = None if action == 'cancel' else arguments
        history.append(dict(role='assistant', content=event['text']))
        request = turn_request(text, **options)
        yield dict(scene_id=scene['id'], step=step, family=candidate['family'], label=action, request=request,
                   prefix_sha256=request_sha256(request), expected=expected, source=candidate['source'])
    if pending or verified or current is not None:
        raise ValueError(f"Preference scene ended with unresolved state in {scene['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = json.loads((args.candidates / 'summary.json').read_bytes())
    rows = pinned_rows(args.candidates / 'candidates.jsonl', source['candidates_sha256'])
    scenes = [row for row in rows if 'timing' not in row]
    requests = [request for row in scenes for request in semantic_requests(row)]
    if {row['id'] for row in scenes} != {row['scene_id'] for row in requests}:
        raise ValueError('Every semantic scene needs at least one sampled decision')
    args.output.mkdir()
    ledger = args.output / 'prefixes.jsonl'
    write_rows(ledger, requests)
    summary = dict(scenes=len(scenes), prefixes=len(requests), by_action=Counter(row['label'] for row in requests),
                   candidates_sha256=source['candidates_sha256'], prefixes_sha256=file_hash(ledger),
                   scripted_history=True, sampled_model=False, preference_training_admitted=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
