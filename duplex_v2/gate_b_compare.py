"""Compare Gate B captures against the exact frozen utterances and checkpoint receipts."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import re
from statistics import median
import wave

from evals.recovery_worker import lookup_receipts


ROUTES = {'answer': 8, 'clarify': 8, 'delegate': 8}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def by_id(rows):
    result = {row['id']: row for row in rows}
    if len(result) != len(rows) or any(not re.fullmatch(r'[a-z0-9-]+', key) for key in result):
        raise ValueError('Invalid or repeated Gate B case ID')
    return result


def cohort(archive, pin):
    source = archive / 'holdout-v4'
    inputs_path = source / 'inputs.json'
    manifest = source / 'manifest.json'
    audit = archive / 'eval-v4-resume326' / 'audit.json'
    if digest(inputs_path) != pin['inputs_sha'] or digest(audit) != pin['audit_sha']:
        raise ValueError('Gate B holdout or input audit differs from the sprint pin')
    proof = json.loads(audit.read_text())
    cases = by_id(json.loads(inputs_path.read_text())['cases'])
    clips = by_id(json.loads(manifest.read_text()))
    if (digest(manifest) != proof['manifest_sha256'] or proof['held_families']
            or set(proof['candidate_pass_cases']) != cases.keys() or clips.keys() != cases.keys()
            or Counter(case['route'] for case in cases.values()) != ROUTES
            or any(case['fold'] != 'EVAL-ONLY' or (case['route'] == 'delegate') != bool(case['fixture'])
                   for case in cases.values())):
        raise ValueError('Gate B needs the complete qualified 24-case input roster')
    for identity, clip in clips.items():
        name = clip['file']
        path = source / name
        if path.name != name or clip['field'] != 'question' or digest(path) != clip['sha256']:
            raise ValueError(f'Unexpected held-out input audio for {identity}')
        with wave.open(str(path), 'rb') as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getnframes()) != (
                    24000, 1, 2, clip['samples']):
                raise ValueError('Unexpected held-out PCM geometry')
            pcm = audio.readframes(clip['samples'])
            if len(pcm) != clip['samples'] * 2:
                raise ValueError('Truncated Gate B input waveform')
        cases[identity]['prompt_pcm_sha'] = sha256(pcm).hexdigest()
    return cases


def verified_deliveries(row):
    """Correlate an injected result with the current executed receipt on the native frame clock."""
    native = [event for event in row['events'] if event['type'] == 'ret' and event['native_trigger'] is True]
    requests = {event['task_id']: event['frame'] for event in native}
    if type(row['requests']) is not int or len(requests) != len(native) or len(native) != row['requests']:
        raise ValueError('Gate B native request count differs from the wire events')
    audit_rets = {event['task_id']: event for event in row['audit'] if event['type'] == 'native_ret'}
    if audit_rets and ({task: event['available_audio_frames'] for task, event in audit_rets.items()} != requests):
        raise ValueError('Gate B native dispatch frames differ between audit and wire')
    wire = {(event['task_id'], event['frame']): event for event in row['events']
            if event['type'] == 'backend_result'}
    delivered = []
    seen = set()
    for event in row['audit']:
        if event['type'] != 'backend_delivered':
            continue
        # Delivery is drained before the engine sees the next input frame.
        frame = event['available_audio_frames'] + 1
        for receipt in lookup_receipts(event['receipts']):
            if receipt.get('executed') is not True:
                continue
            emitted = wire.get((event['task_id'], frame))
            if emitted is None or emitted.get('result_injected') is not True:
                raise ValueError('Gate B executed receipt lacks a matching injected result event')
            if emitted['route'] == 'error':
                continue
            state = event['state']
            task, revision = receipt['task_id'], receipt['revision']
            dispatch = audit_rets.get(task)
            if (task not in requests or task in seen or event['task_id'] != task
                    or requests[task] > event['available_audio_frames'] or state['revision'] != revision
                    or (dispatch is not None and (dispatch['revision'] != revision
                                                  or dispatch['session_id'] != event['session_id']))
                    or state.get('closed') is not True or state.get('cancelled') is not False
                    or receipt.get('read_only') is not True):
                raise ValueError('Gate B delivered a duplicate, stale or unattributed record')
            seen.add(task)
            delivered.append((frame, receipt))
    return len(requests), delivered


def receipt_matches(receipt, fixture):
    return fixture is not None and all(receipt[key] == fixture[key] for key in ('project', 'field', 'value'))


def connected_receipts(row, fixture):
    requests, delivered = verified_deliveries(row)
    matched = sum(receipt_matches(receipt, fixture) for _, receipt in delivered)
    if row['expected_fixture_receipt'] is not bool(matched):
        raise ValueError('Gate B fixture match differs from the backend delivery audit')
    return requests, matched, len(delivered) - matched


def summarize(rows, connected):
    stats = {}
    for route, count in ROUTES.items():
        selected = [row for row in rows if row['route'] == route]
        stats[route] = dict(cases=count, cases_with_request=sum(row['requests'] > 0 for row in selected),
                            requests=sum(row['requests'] for row in selected))
    if connected:
        stats['matching_tool_deliveries'] = sum(row['matching_tool_deliveries'] for row in rows)
        stats['cases_with_matching_tool_delivery'] = sum(row['matching_tool_deliveries'] > 0 for row in rows)
        stats['unexpected_tool_deliveries'] = sum(row['unexpected_tool_deliveries'] for row in rows)
    else:
        timing = [row['first_post_release_signal_compute_ms'] for row in rows
                  if row['first_post_release_signal_compute_ms'] is not None]
        stats['software_timing'] = dict(cases_with_post_release_signal=len(timing),
            median_post_release_signal_ms=median(timing) if timing else None,
            median_simultaneous_signal_ms=median(row['simultaneous_signal_ms'] for row in rows),
            median_step_ms=median(row['step_ms_median'] for row in rows),
            steps_over_80_ms=sum(row['steps_over_80_ms'] for row in rows))
    return stats


def compare(archive, released, clean, export, out, pin, native, training, plan, asr):
    cases = cohort(archive, pin)
    export = json.loads(export.read_text())
    expected_steps = 500 * training['epochs'] // (training['accumulation'] * training['world'])
    if (export['context_commit'] != native['context_commit'] or export['plan_sha256'] != plan
            or export['optimizer_updates'] != expected_steps or export['dtype'] != 'bfloat16'
            or export['model_sha256'] == training['checkpoint_sha256']):
        raise ValueError('Gate B comparison requires the distinct full clean checkpoint export')
    reviewed, identities = {}, {}
    connected = None
    for arm, directory, checkpoint in (('released', released, training['checkpoint_sha256']),
                                       ('clean', clean, export['model_sha256'])):
        path = directory / 'result.json'
        result = json.loads(path.read_text())
        if connected is None:
            connected = result['backend_connected']
        if (type(connected) is not bool or connected is not result['backend_connected']
                or result['arm'] != arm or result['checkpoint_sha'] != checkpoint
                or result['input_audit_sha'] != pin['audit_sha'] or result['voice_sha'] != export['voice_sha256']
                or result['engine']['source_commit'] != native['context_commit']
                or result['engine']['strict_load'] is not True or result['engine']['all_weights_frozen'] is not True
                or result['forced_dispatch'] is not False or result['optimizer_updates'] != 0):
            raise ValueError(f'Unexpected Gate B replay identity for {arm}')
        if connected and (result['external_api_calls'] != 0 or result['backend'] != 'scoped_local_register'
                          or result['asr_revision'] != asr):
            raise ValueError('Connected comparison needs the same pinned local recognizer and worker')
        rows = by_id(result['rows'])
        if rows.keys() != cases.keys():
            raise ValueError(f'Incomplete Gate B replay for {arm}')
        checked = []
        for identity, case in cases.items():
            row = rows[identity]
            if (row['route'] != case['route'] or row['prompt_pcm_sha'] != case['prompt_pcm_sha']
                    or digest(directory / f'{identity}.wav') != row['audio_sha']):
                raise ValueError(f'Gate B prompt or playback changed for {arm}/{identity}')
            current = dict(id=identity, route=row['route'], audio_sha=row['audio_sha'])
            if connected:
                requests, matched, unexpected = connected_receipts(row, case['fixture'])
                current.update(requests=requests, matching_tool_deliveries=matched,
                               unexpected_tool_deliveries=unexpected)
            else:
                frames = row['native_ret_frames']
                if frames != sorted(set(frames)) or any(type(frame) is not int or frame < 0 for frame in frames):
                    raise ValueError(f'Invalid native request frames for {arm}/{identity}')
                current.update(requests=len(frames),
                               **{key: row[key] for key in ('first_post_release_signal_compute_ms',
                                  'simultaneous_signal_ms', 'step_ms_median', 'steps_over_80_ms')})
            checked.append(current)
        reviewed[arm] = dict(stats=summarize(checked, connected), rows=checked)
        identities[arm] = dict(job=result['job'], replay_sha256=digest(path), checkpoint_sha256=checkpoint)
    report = dict(connected=connected, input_roster_sha256=pin['inputs_sha'], voice_sha256=export['voice_sha256'],
                  comparison=reviewed, runs=identities, auditory_review_completed=False, room_audio_scored=False)
    with out.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    return report
