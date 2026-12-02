"""Bind disjoint Gate C preference challenges to their audited evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.dynamics_reward import interaction_window
from duplex_v2.foreground_corpus import frozen_prompt_keys, overlap_checker
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.partial_replay_score import recognition_clock
from duplex_v2.retention import file_hash, prompt_key


def index(rows):
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Preference input has duplicate scene IDs')
    return by_id


def build(*, assembled, windows, recognition, recovery, folds, episodes, frozen):
    """Select train-only scenes while retaining their original timings and truth."""
    audio = index(assembled)
    clocks = index(windows)
    receipts = index(recognition)
    recovery_by_id = index(recovery)
    timed = {key for key, row in audio.items() if row['timing'] is not None}
    if clocks.keys() != timed or receipts.keys() != timed or audio.keys() & recovery_by_id.keys():
        raise ValueError('Preference inputs do not share an exact, disjoint scene inventory')
    sft_keys = {prompt_key(turn['text']) for episode in episodes for turn in episode['decisions']
                if turn.get('receipt') is None}
    seen = overlap_checker(sft_keys)
    heldout = overlap_checker(frozen)
    rows, excluded, timing_folds, coverage = [], Counter(), Counter(), Counter()

    def eligible(texts):
        keys = [prompt_key(text) for text in texts]
        if not keys or not all(keys):
            raise ValueError('Preference scene lacks a user prompt')
        if any(heldout(key) for key in keys):
            excluded['frozen_overlap'] += 1
            return False
        if any(seen(key) for key in keys):
            excluded['sft_overlap'] += 1
            return False
        return True

    for key, scene in sorted(audio.items()):
        if key in timed:
            receipt = receipts[key]
            clock = interaction_window(scene)
            # JSON serialises the tuple spans as arrays.
            if json.loads(json.dumps(clock)) != clocks[key] or clock['fold'] != 'TRAIN':
                raise ValueError(f'Published timing window changed for {key}')
            recognition_clock(scene, receipt)
            if receipt['status'] != 'recognized' or not receipt['partials']:
                excluded['missing_causal_recognition'] += 1
                continue
            meeting = receipt['meeting']
            fold = folds[meeting]
            timing_folds[fold] += 1
            if fold != 'inner-train':
                excluded['meeting_partition'] += 1
                continue
            if not eligible(segment['spoken_text'] for segment in scene['segments'] if segment['role'] == 'user'):
                continue
            window = clock['window']
            if 'hold' in window:
                start, end = window['hold']
                duration_ms = (end - start) * 1000 / window['sample_rate']
                coverage['hold_1500_to_2500_ms'] += 1500 <= duration_ms <= 2500
            rows.append(dict(id=key, source='audited_audio', family=clock['kind'], scene=scene,
                             timing=clock, partial_receipt=receipt, meeting_fold=fold))
        else:
            if scene['category'] not in {'clarify', 'delegation'}:
                raise ValueError(f'Unexpected untimed preference scene {key}')
            if not eligible(segment['spoken_text'] for segment in scene['segments'] if segment['role'] == 'user'):
                continue
            rows.append(dict(id=key, source='audited_audio', family=scene['category'], scene=scene))

    for key, scene in sorted(recovery_by_id.items()):
        if scene['fold'] != 'train':
            raise ValueError('Only TRAIN recovery fixtures may enter the candidate roster')
        if eligible(turn['text'] for turn in scene['turns'] if turn['role'] == 'user'):
            rows.append(dict(id=key, source='register_recovery', family=scene['family'], scene=scene))

    by_source = Counter(row['source'] for row in rows)
    by_family = Counter(row['family'] for row in rows)
    expected = {'overlap', 'same_speaker_pause', 'clarify', 'delegation', 'redirect', 'cancel', 'wait-and-answer'}
    summary = dict(candidates=len(rows), by_source=by_source, by_family=by_family, exclusions=excluded,
                   timing_folds=timing_folds, coverage=coverage, distinct_sft_prompt_keys=len(sft_keys),
                   required_volume_and_families=1000 <= len(rows) <= 1500 and expected <= by_family.keys(),
                   preference_training_admitted=False)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'frozen_root', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sources = json.loads(args.manifest.read_bytes())
    records = {}
    for name in ('assembled', 'windows', 'recognition', 'recovery', 'folds', 'episodes'):
        entry = sources[name]
        path = Path(entry['path'])
        if name == 'folds':
            if file_hash(path) != entry['sha256']:
                raise ValueError('Meeting partition differs from its published digest')
            records[name] = json.loads(path.read_bytes())
        else:
            records[name] = pinned_rows(path, entry['sha256'])
    rows, summary = build(**records, frozen=frozen_prompt_keys(args.frozen_root))
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent, prefix='.preference-roster-') as temporary:
        staged = Path(temporary) / 'output'
        staged.mkdir()
        roster = staged / 'candidates.jsonl'
        write_rows(roster, rows)
        summary.update(candidates_sha256=file_hash(roster), source_manifest_sha256=file_hash(args.manifest))
        (staged / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        staged.rename(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
