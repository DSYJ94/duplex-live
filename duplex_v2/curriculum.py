"""Build executable dialogue truth and open-weight teacher requests for the sprint."""
from collections import Counter
from hashlib import sha256
import json
import random

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.gate_b_scenes import delegation, reply, user


OBJECTS = ('badges', 'chairs', 'trays', 'tickets', 'cables', 'folders', 'mugs', 'plant pots', 'sample bags')
LABELS = ('amber', 'blue', 'copper', 'green', 'jade', 'lilac', 'navy', 'orange', 'pearl', 'rose', 'silver', 'white')
WORKPLACES = ('showroom', 'gallery', 'reading room', 'studio', 'workshop', 'courtyard', 'reception', 'market hall')
REFERENCE_ITEMS = ('brochure', 'label', 'card', 'pass', 'folder', 'badge', 'sample', 'ticket')


def qualitative(category, index, rng):
    """Generate an executable, nonnumeric decision with an observable correction or missing detail."""
    first, second, third, fourth = rng.sample(LABELS, 4)
    place = rng.choice(WORKPLACES)
    a, b = rng.sample(REFERENCE_ITEMS, 2)
    if category == 'qa':
        if index % 4 == 0:
            family = 'match-supplied-key'
            opening = f'In the {place}, the {a} goes in the {first} tray and the {b} goes in the {second} tray. Where does the {a} go?'
            correction, before, after = f'Actually, where does the {b} go?', f'The {first} tray.', f'The {second} tray.'
        elif index % 4 == 1:
            family = 'relative-order'
            opening = (f'The {place} rota runs from {first} to {second}, then {third}, then {fourth}. '
                       f'Which rota group comes immediately after {first}?')
            correction, before, after = f'And immediately after {third}?', f'The {second} group.', f'The {fourth} group.'
        elif index % 4 == 2:
            family = 'local-exception'
            opening = (f'In the {place}, all items go on the {first} shelf, except the {a}, which goes on the {second} shelf. '
                       f'Where do I put the {b}?')
            correction, before, after = f'I meant the {a}. Where does that go?', f'The {first} shelf.', f'The {second} shelf.'
        else:
            family = 'inverse-lookup'
            opening = (f'The {a} has a {first} sticker and the {b} has a {second} sticker in the {place}. '
                       f'Which item has the {second} sticker?')
            correction, before, after = f'Actually, the {first} sticker.', f'The {b}.', f'The {a}.'
        turns = [user(opening), reply('answer', before), user(correction), reply('answer', after)]
    else:
        choice = rng.randrange(2)
        if index % 4 == 0:
            family = 'missing-copy'
            opening = (f'The {place} has a {first} copy of the {a} for visitors and a {second} one for staff. '
                       'Who is the copy for?')
            question = f'Do you mean the {first} copy or the {second} copy?'
            detail, after = (f'The {first} copy.', 'Visitors.') if choice == 0 else (f'The {second} copy.', 'Staff.')
        elif index % 4 == 1:
            family = 'missing-condition'
            opening = (f'For the {place}, put the {a} in the {first} tray if it is signed, or the {second} tray if it is unsigned. '
                       'Which tray should I use?')
            question = f'Is the {a} signed or unsigned?'
            detail = ('It is signed.', 'It is unsigned.')[choice]
            after = f'The {(first, second)[choice]} tray.'
        elif index % 4 == 2:
            family = 'missing-intent'
            opening = (f'In the {place}, pick the {first} {a} to join the workshop or the {second} {a} to join the tour. '
                       f'Which {a} do I need?')
            question = 'Do you want to join the workshop or the tour?'
            detail = ('The workshop, please.', 'The tour, please.')[choice]
            after = f'The {(first, second)[choice]} {a}.'
        else:
            family = 'missing-referent'
            opening = (f'At the {place}, the {a} is behind the {first} door and the {b} is behind the {second} door. '
                       'Which door should I use?')
            question = f'Are you looking for the {a} or the {b}?'
            detail = f'The {(a, b)[choice]}.'
            after = f'The {(first, second)[choice]} door.'
        turns = [user(opening), reply('clarify', question), user(detail), reply('answer', after)]
    return dict(family=family, turns=turns)


def ordinary(index, rng):
    # Make the second answer depend on both the correction and the previous turn.
    item = OBJECTS[index % len(OBJECTS)]
    a, b, c = rng.randrange(21, 81), rng.randrange(2, 19), rng.randrange(20, 43)
    if index % 4 == 0:
        family = 'combined-stock'
        opening = f'We have {a} {item} and another {b} just arrived. How many do we have altogether?'
        correction = f'Actually the second lot contained {c}. What is the total now?'
        first, second = a + b, a + c
    elif index % 4 == 1:
        family = 'remaining-capacity'
        opening = f'We can store {a + c} {item}. There are {b} in already. How many more fit?'
        correction = f'I counted again and there are {c} in there. How many more fit now?'
        first, second = a + c - b, a
    elif index % 4 == 2:
        family = 'batch-size'
        opening = f'I have {b} boxes of {item} with {a} in each. How many {item} is that?'
        correction = f'Make that {c} boxes with the same number in each. How many is that?'
        first, second = a * b, a * c
    else:
        family = 'pack-remainder'
        opening = f'We have {a} {item}. If we only use complete packs of {b}, how many are left over?'
        correction = f'Can you do that again with packs of {c} instead?'
        first, second = a % b, a % c
    return dict(family=family, turns=[user(opening), reply('answer', str(first)),
                                     user(correction), reply('answer', str(second))])


def clarification(index, rng):
    item = OBJECTS[index % len(OBJECTS)]
    a, b = rng.randrange(12, 94), rng.randrange(2, 11)
    if index % 3 == 0:
        family = 'missing-unit'
        units, places = ('centimetres', 2) if index % 2 == 0 else ('millimetres', 3)
        length = a * 10**places + rng.randrange(1, 100)
        surfaces = ('display board', 'cable', 'pipe', 'wall panel', 'workbench')
        opening = f'The {surfaces[index % len(surfaces)]} is {length} long. What is that in metres?'
        question, detail = 'What unit is the length in?', f'That was in {units}.'
        value = f'{a}.{length % 10**places:0{places}d}'.rstrip('0')
    elif index % 3 == 1:
        family = 'ambiguous-set'
        opening = f'How many {item} do we still need for the event? There is a morning list and an evening list.'
        question = 'Do you mean the morning list or the evening list?'
        chosen = 'morning' if index % 2 == 0 else 'evening'
        detail = f'The {chosen} list. It needs {a} {item}, and we already have {b}.'
        value = a - b
    else:
        family = 'missing-rate'
        containers = ('boxes', 'crates', 'baskets', 'totes', 'parcels', 'pallets', 'bags')
        container = containers[index % len(containers)]
        opening = f'If we keep filling {container} at this rate, how many will be ready in {a} minutes?'
        question = f'How many {container} do you fill per minute?'
        detail, value = f'We fill {b} per minute.', a * b
    return dict(family=family, turns=[user(opening), reply('clarify', question),
                                     user(detail), reply('answer', str(value))])


def interaction(index, timing, rng):
    scene = ordinary(index, rng)
    prompt, answer, correction, corrected = scene['turns']
    if timing['kind'] == 'same_speaker_pause':
        turns = [user("Could you work out how many, um"), reply('wait', ''), prompt, answer,
                 correction, corrected]
    else:
        turns = [prompt, reply('answer-start', "Let's work it out from those numbers."),
                 correction, corrected]
    return dict(family=f"{timing['kind']}/{scene['family']}", turns=turns, timing=timing)


def teacher_request(scene):
    """Provide dialogue positions while keeping tool facts and non-speech labels out of the prompt."""
    turns = []
    for index, turn in enumerate(scene['turns']):
        if turn['role'] == 'tool' or turn.get('action') in {'readout', 'wait', 'answer', 'answer-start'}:
            # Grounded and numerical answer text is emitted from the verified truth record.
            turns.append(dict(turn=index, role=turn['role'], fixed=True))
        else:
            turns.append(dict(turn=index, role=turn['role'], reference=turn['text']))
    return dict(id=scene['id'], turns=turns)


def qualitative_request(scene):
    terms = [*LABELS, *WORKPLACES, *REFERENCE_ITEMS, 'signed', 'unsigned', 'visitors', 'staff', 'tour']
    return dict(teacher_request(scene), protected=terms)


def generate(archive, output, settings):
    count = settings['episodes']
    windows = pinned_rows(archive / f'windows-{count}.jsonl', settings['windows_sha256'])
    if (len(windows) != count // 5 or len({row['id'] for row in windows}) != count // 5
            or any(row['fold'] != 'train' or row['kind'] not in {'same_speaker_pause', 'overlap'}
                   for row in windows)):
        raise ValueError('Expected a unique TRAIN window for each interaction scene')
    rng = random.Random(settings['seed'])
    lengths = {'qa': count * 3 // 10, 'clarify': count // 5, 'delegation': count * 3 // 10,
               'interaction': count // 5}

    def grounded(i):
        scene = delegation(i + settings['seed'], rng)
        if scene['family'] != 'wait-and-answer':
            question, answer = ordinary(i, rng)['turns'][:2]
            question['text'] = 'While that is running, one quick question. ' + question['text']
            scene['turns'][2:2] = [question, answer]
        return scene

    def timed(i):
        return interaction(i + count, windows[i], rng)

    builders = {'qa': lambda i: ordinary(i, rng), 'clarify': lambda i: clarification(i, rng),
                'delegation': grounded, 'interaction': timed}
    distinct = set()
    scenes = []
    for category, length in lengths.items():
        for index in range(length):
            for _ in range(200):
                item = builders[category](index)
                inputs = tuple(turn['text'] for turn in item['turns'] if turn['role'] == 'user')
                if inputs not in distinct:
                    break
            else:
                raise ValueError(f'Exhausted unique curriculum cases for {category}/{item["family"]}')
            distinct.add(inputs)
            scenes.append(dict(id=f'curriculum-{len(scenes):05d}', category=category, fold='train', **item))
    output.mkdir(exist_ok=False)
    truth, requests = output / 'truth.jsonl', output / 'teacher-requests.jsonl'
    write_rows(truth, scenes)
    write_rows(requests, map(teacher_request, scenes))
    summary = dict(episodes=len(scenes), categories=lengths, families=Counter(row['family'] for row in scenes),
                   windows_sha256=settings['windows_sha256'], seed=settings['seed'],
                   truth_sha256=sha256(truth.read_bytes()).hexdigest(),
                   requests_sha256=sha256(requests.read_bytes()).hexdigest(),
                   teacher_outputs=0, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def rebalance(archive, output, settings):
    """Write a separate, balanced plan while leaving the queued teacher's pins untouched."""
    from duplex_v2.retention import prompt_key

    originals = pinned_rows(archive / 'truth.jsonl', settings['truth_sha256'])
    if (len(originals) != settings['episodes'] or len({row['id'] for row in originals}) != len(originals)
            or any(row['fold'] != 'train' for row in originals)):
        raise ValueError('Unexpected source curriculum roster')

    def key(scene):
        return tuple(prompt_key(turn['text']) for turn in scene['turns'] if turn['role'] == 'user')

    occupied = {key(row) for row in originals}
    selection, replacements, families = Counter(), Counter(), Counter()
    rng = random.Random(settings['qualitative_seed'])
    scenes = []
    for original in originals:
        category = original['category']
        selection[category] += 1
        if category not in {'qa', 'clarify'} or selection[category] % 2 != 0:
            scenes.append(original)
            continue
        count = replacements[category]
        for _ in range(200):
            candidate = qualitative(category, count, rng)
            signature = key(candidate)
            if signature not in occupied:
                break
        else:
            raise ValueError(f'Could not generate a unique qualitative {category} scene')
        occupied.add(signature)
        replacements[category] += 1
        families[candidate['family']] += 1
        scenes.append(dict(id=f'qualitative-{category}-{count:05d}', replaces=original['id'], fold='train',
                           category=category, **candidate))

    output.mkdir(exist_ok=False)
    truth, requests = output / 'truth.jsonl', output / 'teacher-requests.jsonl'
    write_rows(truth, scenes)
    write_rows(requests, map(teacher_request, scenes))
    report = dict(episodes=len(scenes), categories=dict(selection), qualitative_replacements=dict(replacements),
                  qualitative_families=dict(families), source_truth_sha256=settings['truth_sha256'],
                  truth_sha256=sha256(truth.read_bytes()).hexdigest(),
                  requests_sha256=sha256(requests.read_bytes()).hexdigest(), training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def qualitative_delta(archive, output, source_pin, draft_pin, expected_count):
    """Freeze a separate generation roster for the new cases only."""
    if json.loads((archive / 'summary.json').read_bytes())['source_truth_sha256'] != source_pin:
        raise ValueError('Balanced draft does not derive from the frozen original curriculum')
    scenes = [row for row in pinned_rows(archive / 'truth.jsonl', draft_pin) if 'replaces' in row]
    if (len(scenes) != expected_count or len({row['id'] for row in scenes}) != expected_count
            or len({row['replaces'] for row in scenes}) != expected_count or any(row['fold'] != 'train'
            or row['category'] not in {'qa', 'clarify'} for row in scenes)):
        raise ValueError('Unexpected qualitative replacement roster')

    output.mkdir(exist_ok=False)
    truth, requests = output / 'truth.jsonl', output / 'teacher-requests.jsonl'
    write_rows(truth, scenes)
    write_rows(requests, map(qualitative_request, scenes))
    report = dict(episodes=len(scenes), source_truth_sha256=source_pin, draft_truth_sha256=draft_pin,
                  truth_sha256=sha256(truth.read_bytes()).hexdigest(),
                  requests_sha256=sha256(requests.read_bytes()).hexdigest(), training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
