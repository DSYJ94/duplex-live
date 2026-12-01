"""Build fresh, truth-checked TRAIN scenarios for register recovery rollouts."""

import argparse
from collections import Counter
from pathlib import Path

from duplex_v2.gate_b_audio import write_rows
from duplex_v2.gate_b_scenes import reply, tool, user
from duplex_v2.sft_data import project_scene, projection_contract
from evals.recovery_worker import RecordWorld


DOMAINS = (
    ('Alderbind nursery', 'Rosewick nursery', 'mist cycle interval'),
    ('Port Runnel ferry', 'Ternhook ferry', 'bicycle queue zone'),
    ('Greenmantle apiary', 'Waxhill apiary', 'visitor veil size'),
    ('Pollenwell orchard', 'Cidermead orchard', 'sampling crate label'),
    ('Chalkfern allotment', 'Limefern allotment', 'water rota slot'),
    ('Larchwick studio', 'Thimblewick studio', 'canvas rack identifier'),
    ('Fablewick dairy', 'Milkwold dairy', 'churn wash setting'),
    ('Rushcote sail club', 'Spinnermere sail club', 'buoy locker marker'),
    ('Bramblewick winery', 'Tarnvale winery', 'tasting counter tag'),
    ('Loomwick mill', 'Wortfield mill', 'bobbin rack position'),
    ('Snowcap kiln', 'Ashglen kiln', 'glaze trolley marker'),
    ('Maplefur rescue', 'Hawthorn rescue', 'carrier cleaning bay'),
)

REQUESTS = (
    "I've left my sheet at home. Open the team register for {project} and tell me its {field}.",
    "The {field} at {project} is blank on my copy. Find what the register actually says.",
    "For the handover, I need the recorded {field} at {project}. Can you look it up?",
    "Can you pull up {project} in our register? It's the {field} I'm after.",
)

REDIRECTS = (
    "Hold up, I've given you the wrong site. Use {project}; I still need the same field.",
    "Strike the first name. The entry you want is {project}. Keep the request otherwise.",
    "The handover is for {project} instead. Could you replace your current search?",
    "{project}, sorry. Switch to that entry and find its {field}.",
)

CANCELLATIONS = (
    "I've got what I needed from a colleague. You can abandon the search.",
    "Leave that request unfinished, please. The visit has been called off.",
    "Don't fetch it after all. We're using the other sheet.",
    "Drop the register request. It doesn't need a result now.",
)

LOCAL_EXCHANGES = (
    ("The handover is with Imani after lunch and with Cal in the morning.",
     "While it runs, who's doing the morning handover?", "Cal"),
    ("Ellie is covering the east desk. Arun is covering the west.",
     "I heard Ellie say 'drop the request' to Arun. Where's Ellie stationed?", "east desk"),
    ("One cart carries the labels. The reusable cart carries the folders.",
     "If we have to call off the lookup later, I'll say so. What's on the reusable cart?", "folders"),
    ("Noor will bring the canvas roll and Mack will bring the small box.",
     "Keep the register search open. What is Mack bringing?", "the small box"),
)

MODES = ('lookup', 'redirect', 'cancel', 'missing-record', 'wait-and-answer', 'qa', 'clarify')


def scenario(domain, wording, mode):
    place, alternate, field = DOMAINS[domain]
    number = domain * len(REQUESTS) + wording
    main, replacement = f'{place} annex {wording + 2}', f'{alternate} bay {wording + 6}'
    value, new_value = f'Log {number + 51}-V', f'Ledger {number + 209}-S'
    records = {main: {field: value}, replacement: {field: new_value}}
    scene = dict(id=f'recovery-challenge-{number:03d}-{mode}', fold='train',
                 category=mode if mode in ('qa', 'clarify') else 'delegation', family=mode)

    if mode == 'qa':
        question = (f"Our own shift sheet already says the {field} at {main} is {value}. "
                    'What do I put on the note? Use the value I just gave you.')
        return dict(scene, turns=[user(question), reply('answer', value)])
    if mode == 'clarify':
        question = f'Before I update the {field}, which entry should I use? I have both {main} and {replacement}.'
        return dict(scene, turns=[user(question), reply('clarify', f'Do you mean {main} or {replacement}?')])

    if mode == 'missing-record':
        records[main] = {}
    world = RecordWorld(records)
    revision = world.reserve('original')
    dispatch = dict(tool='lookup_record', task_id='original', revision=revision, project=main, field=field)
    local_fact, local_question, local_answer = LOCAL_EXCHANGES[(domain + wording) % len(LOCAL_EXCHANGES)]
    question = REQUESTS[wording].format(project=main, field=field)
    turns = [user(f'{local_fact} {question}'), reply('delegate', "I'll check the register.", call=dispatch)]
    if mode == 'missing-record':
        try:
            world.read('original', main, field, revision)
        except ValueError:
            unavailable = dict(dispatch, executed=False, reason='missing_record')
        else:
            raise ValueError('An intentionally absent field resolved')
        turns.extend([tool(unavailable), reply('unavailable', "I couldn't verify that in the register.")])
        return dict(scene, records=records, turns=turns)

    initial = world.read('original', main, field, revision)
    if mode in ('wait-and-answer', 'redirect', 'cancel'):
        turns.extend([user(local_question), reply('answer', local_answer)])
    if mode == 'redirect':
        new_revision = world.reserve('replacement')
        request = dict(tool='replace_lookup', task_id='replacement', revision=new_revision,
                       retire=['original'], project=replacement, field=field)
        verified = world.replace_lookup('replacement', ['original'], replacement, field, new_revision)
        if world.deliverable(initial) or not world.deliverable(verified['lookup']):
            raise ValueError('Replacement has invalid receipt ordering')
        turns.extend([user(REDIRECTS[wording].format(project=replacement, field=field)),
                      reply('redirect', "I'll check the other entry.", call=request),
                      tool(verified), reply('readout', new_value, task_id='replacement', revision=new_revision)])
    elif mode == 'cancel':
        cancelled = world.cancel('original')
        if world.deliverable(initial):
            raise ValueError('Cancelled lookup still has a live result')
        turns.extend([user(CANCELLATIONS[wording]), reply('cancel', "I'll stop that lookup.",
                      call=dict(tool='cancel_lookup', task_id='original')), tool(cancelled)])
    else:
        if not world.deliverable(initial):
            raise ValueError('Expected a current receipt')
        turns.extend([tool(initial), reply('readout', value, task_id='original', revision=revision)])
    return dict(scene, records=records, turns=turns)


def generate():
    system, _ = projection_contract()
    scenes = [scenario(domain, wording, mode)
              for domain in range(len(DOMAINS)) for wording in range(len(REQUESTS)) for mode in MODES]
    if len({scene['id'] for scene in scenes}) != len(scenes):
        raise ValueError('Recovery scene identifiers must be unique')
    for scene in scenes:
        project_scene(scene, system)
    return scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new recovery roster path')
    scenes = generate()
    write_rows(args.output, scenes)
    print(dict(scenes=len(scenes), families=dict(Counter(scene['family'] for scene in scenes))))


if __name__ == '__main__':
    main()
