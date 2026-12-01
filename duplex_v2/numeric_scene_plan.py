"""Choose Charlotte number replacements that can unlock audited TRAIN scenes."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import spoken_turn, write_rows
from duplex_v2.numeric_speech import same_quantity
from duplex_v2.retention import file_hash


def select(scenes, quality, proposals, already_verified, excluded):
    by_original = {row['original_clip_id']: row for row in proposals}
    if (len(by_original) != len(proposals) or len({row['clip_id'] for row in proposals}) != len(proposals)
            or already_verified & excluded or not (already_verified | excluded) <= by_original.keys()):
        raise ValueError('Expected distinct numeric corrections and matched pilot outcomes')
    seen = {row['clip_id']: row for row in quality}
    if len(seen) != len(quality):
        raise ValueError('Duplicate first-pass speech audit row')
    for old, row in by_original.items():
        original = seen[old]
        clip = {key: row[key] for key in ('clip_id', 'role', 'spoken_text')}
        if (original['role'] != 'assistant' or original['spoken_text'] != row['original_text']
                or original['wav_sha256'] != row['original_wav_sha256']
                or not same_quantity(row['original_text'], row['spoken_text'])
                or spoken_turn(dict(role='assistant', text=row['spoken_text'])) != clip):
            raise ValueError('Replacement changed the audited assistant quantity or clip identity')

    passing = {code for code, row in seen.items() if row['passed']} - by_original.keys()
    candidates = by_original.keys() - excluded
    output, needed = [], set()
    counts = Counter()
    for scene in scenes:
        if scene['fold'] != 'train':
            raise ValueError('Numeric corrections apply only to the selected TRAIN scenes')
        prompts = [spoken_turn(turn) for turn in scene['turns']]
        missing = {prompt['clip_id'] for prompt in prompts if prompt} - passing
        if missing and missing <= candidates:
            scene = deepcopy(scene)
            for turn, prompt in zip(scene['turns'], prompts, strict=True):
                if prompt and prompt['clip_id'] in missing:
                    turn['acoustic_text'] = by_original[prompt['clip_id']]['spoken_text']
            needed.update(missing)
            counts[(scene.get('timing') or {}).get('kind') or scene['category']] += 1
        output.append(scene)
    reuse = [by_original[key] for key in sorted(needed & already_verified)]
    render = [by_original[key] for key in sorted(needed - already_verified)]
    return output, render, reuse, dict(additional_possible_scenes=dict(counts), new_requests=len(render),
                                       reused_pilot_clips=len(reuse),
                                       request_characters=sum(len(row['spoken_text']) for row in render))


def prepare(scenes, plan, audit, diagnosis, pilot, output):
    roster = json.loads((plan / 'summary.json').read_bytes())
    quality = json.loads((audit / 'summary.json').read_bytes())
    pairs = json.loads((pilot / 'selected.json').read_bytes())
    reports = {mode: json.loads((pilot / f'{mode}.json').read_bytes()) for mode in ('whisper', 'nemotron')}
    scoring = {mode: {row['id']: row for row in report['cases_detail']} for mode, report in reports.items()}
    roster_ids = {row['clip_id'] for row in pairs}
    if any(rows.keys() != roster_ids for rows in scoring.values()):
        raise ValueError('Both independent pilot scores must cover the same requests')
    passed, excluded = set(), set()
    for pair in pairs:
        whisper, nemotron = (scoring[key][pair['clip_id']] for key in ('whisper', 'nemotron'))
        if (whisper['wav_sha256'] != nemotron['wav_sha256'] or any(
                row['original_clip_id'] != pair['original_clip_id'] for row in (whisper, nemotron))):
            raise ValueError('Pilot recognizers must have evaluated the same replacement audio')
        accepted = whisper['exact'] and nemotron['exact'] and whisper['usable_word_clock'] and whisper['peak'] <= .995
        (passed if accepted else excluded).add(pair['original_clip_id'])
    changes, render, reuse, counts = select(
        pinned_rows(scenes, roster['source_scenes_sha256']),
        pinned_rows(audit / 'quality.jsonl', quality['quality_sha256']),
        [json.loads(line) for line in diagnosis.read_bytes().splitlines()], passed, excluded)

    output.mkdir()
    write_rows(output / 'scenes.jsonl', changes)
    write_rows(output / 'render.jsonl', render)
    write_rows(output / 'reuse-pilot.jsonl', reuse)
    result = dict(**counts, scenes=len(changes), source_scenes_sha256=file_hash(output / 'scenes.jsonl'),
                  authored_scenes_sha256=roster['source_scenes_sha256'], training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scenes', 'plan', 'audit', 'diagnosis', 'pilot', 'output'):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
