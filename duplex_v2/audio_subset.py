"""Select the compact Charlotte conditioning and interaction rosters from reviewed TRAIN."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import spoken_turn


SCENES_PER_FAMILY = {'interaction': 96, 'delegation': 120, 'clarify': 24}
VOICE_COUNTS = {
    ('clarify', 'clarify'): 160,
    ('qa', 'answer'): 40,
    ('clarify', 'answer'): 96,
    ('delegation', 'readout'): 29,
    ('delegation', 'delegate'): 1,
    ('delegation', 'redirect'): 1,
    ('delegation', 'cancel'): 1,
    ('delegation', 'unavailable'): 1,
    ('interaction', 'answer-start'): 1,
    ('interaction', 'answer'): 22,
}


def order(value):
    return sha256(value.encode()).digest()


def spread(rows, count, families, identify):
    buckets = defaultdict(list)
    for row in rows:
        buckets[families(row)].append(row)
    ranked = []
    for family, bucket in buckets.items():
        for position, row in enumerate(sorted(bucket, key=lambda row: order(identify(row)))):
            ranked.append((position, family, order(identify(row)), row))
    if len(ranked) < count:
        raise ValueError(f'Only {len(ranked)} candidates for a {count}-row stratum')
    return [item[-1] for item in sorted(ranked, key=lambda item: item[:3])[:count]]


def select_scenes(scenes):
    families = defaultdict(list)
    for scene in scenes:
        if scene['category'] in SCENES_PER_FAMILY:
            families[scene['category'], scene['family']].append(scene)
    if Counter(category for category, _ in families) != {'interaction': 8, 'delegation': 5, 'clarify': 7}:
        raise ValueError('Expected the frozen TRAIN scene families')
    return [
        scene for (category, _), group in sorted(families.items())
        for scene in sorted(group, key=lambda row: order(row['id']))[:SCENES_PER_FAMILY[category]]
    ]


def select_voices(scenes):
    candidates = defaultdict(dict)
    for scene in sorted(scenes, key=lambda row: order(row['id'])):
        for index, turn in enumerate(scene['turns']):
            kind = (scene['category'], turn.get('action'))
            if turn['role'] != 'assistant' or kind not in VOICE_COUNTS:
                continue
            clip = spoken_turn(turn)
            if not clip:
                continue
            words = len(clip['spoken_text'].split())
            minimum = 1 if kind == ('interaction', 'answer') else 2
            if minimum <= words <= 18:
                candidates[kind].setdefault(clip['clip_id'], dict(clip, scene_id=scene['id'],
                    family=scene['family'], category=kind[0], action=kind[1], turn=index))
    chosen = []
    used = set()
    for kind, count in VOICE_COUNTS.items():
        rows = [row for key, row in candidates[kind].items() if key not in used]
        new = spread(rows, count, lambda row: row['family'], lambda row: row['clip_id'])
        chosen.extend(new)
        used.update(row['clip_id'] for row in new)
    return chosen


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')


def prepare(reviewed, output):
    receipt = json.loads((reviewed / 'summary.json').read_bytes())
    scenes = pinned_rows(reviewed / 'scenes.jsonl', receipt['scenes_sha256'])
    if (len(scenes) != receipt['episodes'] or len({row['id'] for row in scenes}) != len(scenes)
            or any(row['fold'] != 'train' for row in scenes)):
        raise ValueError('Expected the reviewed TRAIN roster')
    shortlist = select_scenes(scenes)
    if len(shortlist) != 1536:
        raise ValueError('Incomplete interaction roster')
    voices = select_voices(scenes)
    report = dict(
        source_scenes_sha256=receipt['scenes_sha256'], interaction_scenes=len(shortlist),
        scene_categories=dict(Counter(row['category'] for row in shortlist)),
        timing_classes=dict(Counter(row['family'].split('/', 1)[0] for row in shortlist
                                    if row['category'] == 'interaction')),
        charlotte_utterances=len(voices), voice_categories=dict(Counter(row['category'] for row in voices)),
        voice_words=sum(len(row['spoken_text'].split()) for row in voices),
        voice_characters=sum(len(row['spoken_text']) for row in voices),
    )
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'subset'
        stage.mkdir(mode=0o700)
        write_rows(stage / 'interaction-scenes.jsonl', shortlist)
        write_rows(stage / 'charlotte-utterances.jsonl', voices)
        (stage / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reviewed', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.reviewed, args.output)))
