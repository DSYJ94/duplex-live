"""Assemble the audited subset of the Gate C stereo scene roster for replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.dynamics_reward import interaction_window
from duplex_v2.gate_b_audio import TimingFitError, align_scene, layout, load_clip, spoken_turn, write_audio, write_rows
from duplex_v2.retention import file_hash


def assemble(scenes_path, scene_plan, catalog, audit, output):
    plan = json.loads((scene_plan / 'summary.json').read_bytes())
    scenes = pinned_rows(scenes_path, plan['source_scenes_sha256'])
    if (len(scenes) != plan['scenes'] or len({scene['id'] for scene in scenes}) != len(scenes)
            or any(scene['fold'] != 'train' or not re.fullmatch(r'[A-Za-z0-9_-]+', scene['id']) for scene in scenes)):
        raise ValueError('Expected the selected TRAIN scene roster')
    receipt = json.loads((audit / 'summary.json').read_bytes())
    clips = pinned_rows(audit / 'quality.jsonl', receipt['quality_sha256'])
    words = {row['clip_id']: row for row in clips}
    if len(words) != len(clips) or len(words) != receipt['clips']:
        raise ValueError('Expected a complete speech audit inventory')
    catalog_hash = file_hash(catalog / 'clips.jsonl')
    if catalog_hash != receipt['rendered_sha256']:
        raise ValueError('Speech audit does not match the waveform catalog')

    def read_clip(key):
        pcm, digest = load_clip(catalog / f'{key}.wav')
        if words[key]['wav_sha256'] != digest:
            raise ValueError(f'Waveform changed after speech audit for {key}')
        return pcm, digest

    if output.exists():
        raise FileExistsError(output)
    accepted, windows, excluded = [], [], []
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'replay'
        stage.mkdir(mode=0o700)
        for scene in scenes:
            scene_id = scene['id']
            requests = {clip['clip_id'] for turn in scene['turns'] if (clip := spoken_turn(turn))}
            missing = requests - words.keys()
            if missing:
                excluded.append(dict(id=scene_id, reason='unaudited_clips', clips=sorted(missing)))
                continue
            failed = sorted(key for key in requests if not words[key]['passed'])
            if failed:
                excluded.append(dict(id=scene_id, reason='failed_speech_audit', clips=failed))
                continue
            try:
                segments, events, samples = layout(scene, read_clip, strict_timing=True)
            except TimingFitError as error:
                excluded.append(dict(id=scene_id, reason='insufficient_speech_for_overlap', clips=error.clips))
                continue
            row = dict(id=scene_id, category=scene['category'], family=scene['family'], timing=scene.get('timing'),
                       samples=samples, wav=f'{scene_id}.wav', segments=segments, events=events)
            clocks, failed = align_scene(scene, row, words)
            if failed or not all(clocks.values()):
                raise ValueError(f'Expected timed speech on both channels for {scene_id}')
            waveform = stage / row['wav']
            write_audio(waveform, segments, samples)
            row['wav_sha256'] = file_hash(waveform)
            row['words'] = clocks
            for segment in segments:
                del segment['pcm']
            if row['timing']:
                windows.append(interaction_window(row))
            accepted.append(row)
        report = dict(
            selected_scenes=len(scenes), assembled_scenes=len(accepted),
            categories=dict(Counter(row['category'] for row in accepted)),
            timing_windows=dict(Counter(window['kind'] for window in windows)),
            exclusions=dict(Counter(row['reason'] for row in excluded)),
            scene_roster_sha256=plan['source_scenes_sha256'], speech_audit_sha256=receipt['quality_sha256'],
            training_admitted=False,
        )
        write_rows(stage / 'audio.jsonl', accepted)
        write_rows(stage / 'timing-windows.jsonl', windows)
        write_rows(stage / 'excluded.jsonl', excluded)
        (stage / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scenes_path', 'scene_plan', 'catalog', 'audit', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assemble(args.scenes_path, args.scene_plan, args.catalog, args.audit, args.output)))
