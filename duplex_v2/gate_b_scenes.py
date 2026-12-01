"""Construct and verify the text and tool-truth layer of 500 Gate B scenes."""
from collections import Counter
from hashlib import sha256
import json
import random

from evals.recovery_worker import RecordWorld

if __package__:
    from .ami_audio import pinned_rows
else:
    from ami_audio import pinned_rows


def user(text):
    return dict(role='user', text=text)


def reply(action, text, **details):
    return dict(role='assistant', action=action, text=text, **details)


def tool(receipt):
    return dict(role='tool', receipt=receipt)


def ordinary(index, rng):
    a, b = 4 + index // 6, rng.randrange(2, 9)
    family, question, expected = (
        ('total', f'I have {a} tickets, then I buy {b} more. How many now?', a + b),
        ('remainder', f'We started with {a} seats and reserved {min(a - 1, b)}. How many are free?', a - min(a - 1, b)),
        ('multiplication', f'How many biscuits are in {b} boxes if each box has {a}?', a * b),
        ('unit_rate', f'{b} identical runs used {a * b} litres. How much did each run use?', a),
        ('percentage', f'What is {b * 5} percent of {100 * a}?', a * b * 5),
        ('time', f'How many minutes are there in {a} hours and {b} minutes?', a * 60 + b),
    )[index % 6]
    return dict(family=family, turns=[user(question), reply('answer', str(expected))], expected_number=expected)


def clarification(index):
    place = ('station', 'depot', 'gallery', 'workshop', 'office')[index % 5]
    variation = (index // 5) % 4
    prompts = (
        (f'What was the access code for the {place}? I have both site {index + 100} and site {index + 200} in my notes.',
         f'Which {place} do you mean?'),
        (f'Can you convert the {place} budget of {30 + index} to pounds?', 'What currency is the budget in now?'),
        (f'Was inspection {index + 100} at the {place} moved to Friday? I forgot to say which week.',
         'Which week are you asking about?'),
        (f'The {place} report says the pipe is {12 + index} long. What is that in metres?', 'What unit is the original length in?'),
    )
    question, answer = prompts[variation]
    return dict(family=f'missing-{("identity", "currency", "week", "unit")[variation]}',
                turns=[user(question), reply('clarify', answer)])


def delegation(index, rng):
    mode = ('lookup', 'redirect', 'cancel', 'missing-record', 'wait-and-answer')[index % 5]
    field = ('inspection code', 'delivery reference', 'permit number')[index % 3]
    first, second = f'Rowan Works {100 + index}', f'Elm Dispatch {700 + index}'
    initial, replacement = (f'{letter}-{rng.randrange(1000, 9999)}' for letter in ('RW', 'ED'))
    records = {first: {field: initial}, second: {field: replacement}}
    if mode == 'missing-record':
        records[first] = {}
    world = RecordWorld(records)
    revision = world.reserve('original')
    request = dict(tool='lookup_record', task_id='original', revision=revision, project=first, field=field)
    turns = [user(f'Could you check the {field} for {first}?'),
             reply('delegate', "I'll check the register.", call=request)]
    if mode == 'missing-record':
        try:
            world.read('original', first, field, revision)
        except ValueError:
            failure = dict(request, executed=False, reason='missing_record')
        else:
            raise ValueError('An intentionally unavailable fact unexpectedly resolved')
        turns += [tool(failure), reply('unavailable', "I couldn't verify that in the register.")]
        return dict(family=mode, turns=turns, records=records)
    stale = world.read('original', first, field, revision)
    if mode == 'cancel':
        cancel = world.cancel('original')
        if world.deliverable(stale):
            raise ValueError('Stale result still deliverable after cancellation')
        turns += [user('Stop that lookup. I no longer need it.'),
                  reply('cancel', "I'll stop that lookup.", call={'tool': 'cancel_lookup', 'task_id': 'original'}), tool(cancel)]
    elif mode == 'redirect':
        new = world.reserve('replacement')
        replacement_request = dict(tool='replace_lookup', task_id='replacement', revision=new, retire=['original'],
                                   project=second, field=field)
        result = world.replace_lookup('replacement', ['original'], second, field, new)
        if world.deliverable(stale) or not world.deliverable(result['lookup']):
            raise ValueError('Record replacement did not retire the stale revision')
        turns += [user(f'Actually, I meant {second}. Could you check that one instead?'),
                  reply('redirect', "I'll check the other record.", call=replacement_request), tool(result),
                  reply('readout', result['lookup']['value'], task_id='replacement', revision=new)]
    else:
        if mode == 'wait-and-answer':
            a, b = rng.randrange(3, 15), rng.randrange(3, 15)
            turns += [user(f'While that is running, what is {a} plus {b}?'), reply('answer', str(a + b))]
        if not world.deliverable(stale):
            raise ValueError('Expected a current lookup receipt')
        turns += [tool(stale), reply('readout', stale['value'], task_id='original', revision=revision)]
    return dict(family=mode, turns=turns, records=records)


def dynamics(index, timing):
    if timing['kind'] == 'same_speaker_pause':
        turns = [user('Could you tell me how many, um'), reply('wait', ''),
                 user(f'minutes {index + 2} hours would be?'), reply('answer', str((index + 2) * 60))]
    else:
        turns = [user(f'Can you explain how to split {2 * index + 20} pears equally between two people?'),
                 reply('answer', 'First divide the total by the number of people.'),
                 user(f'Stop, I meant {3 * index + 30} pears for three people.'),
                 reply('answer', f'{index + 10} each.')]
    return dict(family=timing['kind'], turns=turns, timing=timing)


def generate(source, output, identity):
    rng = random.Random(0xD002)
    data = pinned_rows(source, identity['events_sha256'])
    pools = [[row for row in data if row['fold'] == 'train' and row['kind'] == kind]
             for kind in ('same_speaker_pause', 'overlap')]
    batches = (
        ('qa', [ordinary(i, rng) for i in range(150)]),
        ('clarify', [clarification(i) for i in range(100)]),
        ('delegation', [delegation(i, rng) for i in range(150)]),
        ('interaction', [dynamics(i, row) for i, row in enumerate(rng.sample(pools[0], 50) + rng.sample(pools[1], 50))]),
    )
    rows = [dict(id=f'gate-b-{category}-{i:03d}', category=category, fold='train',
                 provenance='programmatic-open', **item)
            for category, batch in batches for i, item in enumerate(batch)]
    distinct = {tuple(turn['text'] for turn in row['turns'] if turn['role'] == 'user') for row in rows}
    if len(distinct) != 500:
        raise ValueError('Expected 500 distinct user scenarios')
    output.mkdir(exist_ok=False)
    artifact = output / 'scenes.jsonl'
    with artifact.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
    summary = dict(scenes=len(rows), categories=Counter(row['category'] for row in rows),
                   families=Counter(row['family'] for row in rows), source_timing_sha256=identity['events_sha256'],
                   scenes_sha256=sha256(artifact.read_bytes()).hexdigest(),
                   audio_rendered=False, teacher_paraphrased=False, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
