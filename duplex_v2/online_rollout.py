"""Run one version-bound, interactive TRAIN episode on a virtual dialogue clock."""

from hashlib import sha256
from math import isfinite
import re

from duplex_v2.foreground_contract import PROBE_PAUSE_MS, receipt_text, request_sha256, scoped_tool_arguments, turn_request
from duplex_v2.live import (_CANCEL_CONFIRM_SECONDS, _CONFIRM_CANCEL, _KEEP_LOOKUP, resolve_spoken_field,
                            resolve_spoken_project, spoken_request)
from duplex_v2.rollout_policy import tokens_for_version
from duplex_v2.speech import foreground_events
from evals.recovery_worker import RecordWorld


async def sampled_suffix(sample, version, score_reference, reference_export_sha256, temperature):
    tokens = list(tokens_for_version(sample['completion'], version))
    prompt = list(sample['prompt_token_ids'])
    if not prompt or any(type(token) is not int or token < 0 for token in prompt + tokens):
        raise ValueError('Online rollouts require exact prompt and completion token IDs')
    if sample['sampling_temperature'] != temperature:
        raise ValueError('Sampled decision used a different rollout temperature')
    result = dict(input_ids=prompt + tokens, assistant_positions=list(range(len(prompt), len(prompt) + len(tokens))))
    result['behavior_logprobs'] = checked_logprobs(sample['behavior_logprobs'], len(tokens), 'behavior')
    if score_reference is not None:
        result = await attach_reference(result, score_reference, reference_export_sha256, temperature)
    return result


def checked_logprobs(scores, expected, role):
    values = list(scores)
    if len(values) != expected or any(type(value) not in (int, float) or not isfinite(value) or value > 0
                                      for value in values):
        raise ValueError(f'Invalid sampled suffix {role} probabilities')
    return values


async def attach_reference(decision, score_reference, export_sha256, temperature):
    ids, positions = decision['input_ids'], decision['assistant_positions']
    if ('reference_logprobs' in decision or not positions or positions[0] < 1
            or positions != list(range(positions[0], len(ids)))):
        raise ValueError('Expected the untouched sampled suffix for reference scoring')
    cut = positions[0]
    reference = await score_reference(ids[:cut], ids[cut:], temperature=temperature)
    if reference['foreground_export_sha256'] != export_sha256:
        raise ValueError('Sampled decision used a different frozen reference')
    return dict(decision, reference_logprobs=checked_logprobs(reference['logprobs'], len(positions), 'reference'))


async def score_deferred_episode(episode, score_reference):
    """Seal a deferred capture after an independent reference pass over the original tokens."""
    if episode.get('reference_pending') is not True:
        raise ValueError('Expected an episode awaiting independent reference scoring')
    decisions = [await attach_reference(row, score_reference, episode['reference_export_sha256'],
                                         episode['sampling_temperature']) for row in episode['decisions']]
    return dict(episode, decisions=decisions, reference_pending=False)


async def sampled_decision(choice, request):
    async def stream():
        message = choice['message']
        delta = dict(content=message.get('content'))
        if calls := message.get('tool_calls'):
            delta['tool_calls'] = [dict(call, index=index) for index, call in enumerate(calls)]
        yield dict(delta=delta, finish_reason=choice['finish_reason'])

    action, text, arguments = 'answer', [], {}
    async for kind, value in foreground_events(stream(), allow_live_fallbacks=True):
        if kind == 'text':
            text.append(value)
        elif kind == 'tool':
            action, raw = value
            arguments = scoped_tool_arguments(request, action, raw)
        else:
            action = kind
    return action, ''.join(text).strip(), arguments


async def run_episode(*, case, next_event, sample, score_reference, policy, worker, reference_export_sha256,
                      sample_id, temperature):
    """Run adaptive user events and save each sampled decision for online training.

    next_event sees the public outcomes, so user recovery can depend on what was
    spoken. Tick events advance virtual time without inventing a user turn.
    """
    if (case['fold'] != 'train' or not re.fullmatch(r'[a-f0-9]{64}', reference_export_sha256)
            or type(sample_id) is not int or sample_id < 0 or not isfinite(temperature) or temperature <= 0):
        raise ValueError('Online episodes need a TRAIN case and frozen reference export')
    world = RecordWorld(case['records'])
    history, trace, decisions, due = [], [], [], []
    pending, confirmation = None, None
    listening, turns, now, dispatches = False, 0, 0, 0

    def append(role, text):
        if text:
            history.append(dict(role=role, content=text))

    def retire():
        nonlocal pending, confirmation
        identity = pending['task_id']
        world.cancel(identity)
        pending, confirmation = None, None
        return identity

    async def decide(text, *, pause, state, context=None):
        request = turn_request(text, pause_ms=pause, history=history, state=state, pending=context)
        key = f"{version}:{case['id']}:{sample_id}:{len(decisions)}"
        seed = int.from_bytes(sha256(key.encode()).digest()[:4], 'big')
        sampled = await sample(request, version, seed=seed)
        suffix = await sampled_suffix(sampled, version, score_reference, reference_export_sha256, temperature)
        decisions.append(dict(**suffix, request_sha256=request_sha256(request)))
        try:
            return await sampled_decision(sampled['choice'], request)
        except (ValueError, KeyError, TypeError):
            return 'invalid', '', {}

    async with policy.episode() as version:
        for _ in range(32):
            event = next_event(tuple(trace))
            if event is None:
                break
            kind, at = event['kind'], event['at_ms']
            if type(at) is not int or at < now:
                raise ValueError('Episode events must follow the virtual clock')
            now = at
            outcome = dict(kind=kind, at_ms=now)
            if kind == 'tick':
                trace.append(outcome)
                if listening:
                    outcome['receipt_deferred'] = True
                    continue
                while due and due[0]['at_ms'] <= now:
                    item = due.pop(0)
                    if not world.deliverable(item):
                        trace.append(dict(kind='stale_receipt_dropped', task_id=item['task_id'], at_ms=now))
                        continue
                    if item['scope'] == 'register_pending':
                        raw = world.read(item['task_id'], item['project'], item['field'], item['revision'])
                        receipt = dict(task=item['context'], status='verified', value=str(raw['value']))
                    else:
                        value = await worker(item['goal'], item['summary'])
                        receipt = dict(task=item['goal'], status='provider_result' if value else 'unavailable',
                                       value=value or '')
                    world.finish(item['task_id'], item['revision'])
                    pending, confirmation = None, None
                    action, spoken, _ = await decide(receipt_text(receipt), pause=PROBE_PAUSE_MS, state='receipt')
                    if action == 'answer':
                        append('assistant', spoken)
                    trace.append(dict(kind='receipt', task_id=item['task_id'], at_ms=now, action=action,
                                      spoken=spoken, receipt=receipt))
                continue
            if kind not in {'partial', 'turn', 'interrupt'}:
                raise ValueError('Unknown online episode event')

            text = event['text']
            if kind == 'interrupt' and history and history[-1]['role'] == 'assistant':
                interrupted = history.pop()['content']
                heard = event['heard_chars']
                if type(heard) is not int or not 0 <= heard <= len(interrupted):
                    raise ValueError('Invalid heard prefix at interruption')
                append('assistant', interrupted[:heard])
                outcome.update(stopped=interrupted[heard:], heard=interrupted[:heard])
            listening = kind == 'partial'
            if not listening:
                turns += 1
                if turns > 8:
                    raise ValueError('Online episodes allow up to eight committed user turns')
            if confirmation is not None and now >= confirmation:
                confirmation = None
            if not listening and confirmation is not None:
                if _CONFIRM_CANCEL.fullmatch(text):
                    outcome.update(action='confirmed_cancel', retired=retire(), spoken='I’ve cancelled it.')
                    append('user', text)
                    append('assistant', outcome['spoken'])
                    trace.append(outcome)
                    continue
                if _KEEP_LOOKUP.fullmatch(text):
                    confirmation = None
                    outcome.update(action='keep_pending', spoken='I’ll keep it running.')
                    append('user', text)
                    append('assistant', outcome['spoken'])
                    trace.append(outcome)
                    continue

            state, context = (pending['scope'], pending['context']) if pending else ('idle', None)
            action, spoken, args = await decide(text, pause=event['pause_ms'], state=state, context=context)
            outcome.update(action=action, spoken=spoken, text=text)
            if listening:
                outcome['premature_takeover'] = action not in {'wait', 'backchannel', 'invalid'}
                trace.append(outcome)
                continue
            append('user', text)
            if action in {'lookup_record', 'replace_lookup', 'cancel_lookup'}:
                project = resolve_spoken_project(args['project'], world.records)
                field = resolve_spoken_field(args['field'], world.records[project]) if project else None
                same = pending and (project, field) == (pending.get('project'), pending.get('field'))
                if field is None or action == 'cancel_lookup' and not same or action == 'replace_lookup' and same:
                    outcome.update(action='invalid', spoken='')
                elif action == 'cancel_lookup':
                    intent, _ = spoken_request(text, world.records, pending_task=True, pending_field=field,
                                               pending_project=project)
                    if intent == 'cancel':
                        outcome['retired'] = retire()
                    else:
                        confirmation = now + 1000 * _CANCEL_CONFIRM_SECONDS
                        outcome.update(action='confirm_cancel', spoken='Should I cancel the lookup?')
                else:
                    if pending:
                        outcome['retired'] = retire()
                    dispatches += 1
                    task_id = f'lookup-{dispatches}'
                    pending = dict(task_id=task_id, revision=world.reserve(task_id), scope='register_pending',
                                   context=f'{field} of {project}', project=project, field=field)
            elif action == 'cancel_task':
                outcome['retired'] = retire()
            elif action in {'delegate_task', 'redirect_task'}:
                if pending:
                    outcome['retired'] = retire()
                dispatches += 1
                task_id = f'task-{dispatches}'
                pending = dict(task_id=task_id, revision=world.reserve(task_id), scope='task_pending',
                               context=args['goal'], goal=args['goal'], summary=args['context_summary'])
            if outcome['action'] in {'lookup_record', 'replace_lookup', 'delegate_task', 'redirect_task'}:
                delay = case['worker_delay_ms']
                if type(delay) is not int or delay < 0:
                    raise ValueError('Expected an explicit virtual worker delay')
                due.append(dict(**pending, at_ms=now + delay))
                outcome['dispatched'] = pending['task_id']
            append('assistant', outcome['spoken'])
            trace.append(outcome)
        else:
            raise ValueError('Online episode exceeded its event budget')

    if listening or not 4 <= turns <= 8 or not decisions:
        raise ValueError('Expected four to eight committed online user turns with sampled decisions')
    return dict(case=case['id'], sample_id=sample_id, version=version, user_turns=turns, trace=trace, decisions=decisions,
                sampling_temperature=temperature, reference_pending=score_reference is None,
                completion_tokens=sum(len(row['assistant_positions']) for row in decisions),
                reference_export_sha256=reference_export_sha256)
