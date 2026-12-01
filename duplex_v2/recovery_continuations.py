"""Resume a register rollout from observed TRAIN history and verified pending work."""
from hashlib import sha256
import json

from duplex_v2.live import _record_key
from duplex_v2.recovery_prefixes import first_action_failure, tool_calls
from duplex_v2.sft_data import project_scene, projection_contract
from evals.recovery_worker import RecordWorld


async def resume(scene, prefix, ask):
    """Replay the prefix in a fresh register, then request only the missing decisions."""
    observed = prefix['prefix']
    step = prefix['step']
    digest = sha256(json.dumps(observed, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if (scene['fold'] != 'train' or scene['id'] != prefix['scene_id']
            or not observed or len(observed) != step or digest != prefix['prefix_sha256']):
        raise ValueError('Expected the observed TRAIN prefix before the failure')
    system, _ = projection_contract()
    expected = project_scene(scene, system)['messages'][1:]
    if step >= len(expected) or expected[step]['role'] != 'assistant':
        raise ValueError('The recovery step must resume at an assistant decision')
    if first_action_failure(expected[:step], observed) != (None, 'matched_actions'):
        raise ValueError('The recovery prefix has a mismatched action or context')

    world = RecordWorld(scene.get('records', {}))
    projects = {_record_key(project): project for project in world.records}
    fields = {_record_key(field): field for record in world.records.values() for field in record}
    trace, history, content_checks = [], [], []
    pending = ready = exposed = None
    question = None
    for index, reference in enumerate(expected):
        role = reference['role']
        replayed = observed[index] if index < step else None
        if role == 'user':
            question = reference['content']
            history.append(('user', question))
            actual = dict(role=role, text=question)
        elif role == 'tool':
            if pending is None or ready != json.loads(reference['content']):
                raise ValueError('The resumed register did not execute its expected receipt')
            task_id, revision, _, _ = pending
            if ready['status'] != 'cancelled':
                if not world.deliverable(dict(task_id=task_id, revision=revision)):
                    raise ValueError('A retired receipt cannot be delivered')
                world.finish(task_id, revision)
                exposed = ready
            actual = dict(role=role, receipt=ready)
            pending = ready = None
        elif replayed is not None:
            actual = replayed
        elif exposed is not None:
            if exposed['status'] == 'verified':
                text = 'The {field} for {project} is {value}.'.format(**exposed)
            else:
                text = "I couldn't verify that in the register."
            actual = dict(role=role, text=text, source='verified_receipt')
        else:
            active = None if pending is None else (pending[3], pending[2])
            operation, value = await ask(question, history=tuple(history[:-1]), pending=active)
            if operation == 'answer':
                actual = dict(role=role, text=value, source='model')
                content_checks.append(dict(step=index, question=question, reply=value,
                                           target=reference['content'], lookup_pending=active is not None))
            else:
                field, project = value
                arguments = dict(field=fields.get(_record_key(field), field),
                                 project=projects.get(_record_key(project), project))
                actual = dict(role=role, text='', source='model', tool_calls=[
                    dict(type='function', function=dict(name=operation, arguments=arguments))])
        trace.append(replayed if replayed is not None else actual)
        if index >= step:
            failure, status = first_action_failure(expected[:index + 1], trace)
            if status != 'matched_actions':
                return dict(trace=trace, failure=failure, status=status, structural_passed=False,
                            content_checks=content_checks)
        if role != 'assistant':
            continue
        actions = tool_calls(actual)
        if not actions:
            history.append(('assistant', actual['text']))
            exposed = None
            continue
        action, = actions
        operation = action['name']
        project, field = (action['arguments'][name] for name in ('project', 'field'))
        if operation == 'cancel_lookup':
            task_id, revision, _, _ = pending
            cancelled = world.cancel(task_id)
            if cancelled['revision'] != revision or world.deliverable(cancelled):
                raise ValueError('Cancellation did not retire the resumed request')
            ready = dict(status='cancelled')
            continue
        task_id = f'recovery-{index}'
        revision = world.reserve(task_id)
        if operation == 'replace_lookup':
            original, original_revision, _, _ = pending
            receipt = world.replace_lookup(task_id, [original], project, field, revision)['lookup']
            if world.deliverable(dict(task_id=original, revision=original_revision)):
                raise ValueError('Redirect left its predecessor deliverable')
        elif field in world.records.get(project, {}):
            receipt = world.read(task_id, project, field, revision)
        else:
            receipt = None
        pending = (task_id, revision, project, field)
        ready = (dict(status='verified', project=project, field=field, value=receipt['value'])
                 if receipt else dict(status='unavailable', project=project, field=field))
    return dict(trace=trace, failure=None, status='matched_actions', structural_passed=True,
                content_checks=content_checks)
