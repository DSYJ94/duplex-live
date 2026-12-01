"""Audit Charlotte quantity replacements and reassemble the selected TRAIN scenes."""
import argparse
import json
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import load_clip, write_rows
from duplex_v2.numeric_speech import same_quantity
from duplex_v2.retention import file_hash


def load_requests(plan, render, pilot):
    sources = ((plan / 'render.jsonl', render), (plan / 'reuse-pilot.jsonl', pilot))
    rows = [(row, directory) for ledger, directory in sources
            for line in ledger.read_bytes().splitlines() if (row := json.loads(line))]
    if not rows or len(rows) != len({row['clip_id'] for row, _ in rows}):
        raise ValueError('Expected distinct render and reuse requests')
    return rows


def audit(rows, snapshot, output):
    import numpy as np
    from scipy.signal import resample_poly
    from data.venus.asr import words
    from duplex_v2.gate_b_audit import whisper_recognizer, word_clock

    recognizer = whisper_recognizer(snapshot)

    def scores():
        for row, directory in rows:
            code = row['clip_id']
            receipt = json.loads((directory / 'receipts' / (code + '.json')).read_bytes())
            clip = {key: row[key] for key in ('clip_id', 'role', 'spoken_text')}
            if (any(receipt[key] != value for key, value in clip.items())
                    or receipt['synthetic_source_id'] != 'charlotte'
                    or not same_quantity(row['original_text'], clip['spoken_text'])):
                raise ValueError('Quantity render differs from the approved request')
            wav = directory / (code + '.wav')
            pcm, digest = load_clip(wav)
            with wave.open(str(wav)) as reader:
                raw = np.frombuffer(reader.readframes(reader.getnframes()), dtype='<i2')
            if digest != receipt['wav_sha256'] or len(raw) != receipt['samples']:
                raise ValueError('Quantity replacement audio changed')
            peak = float(np.abs(raw.astype(np.float32)).max() / 32768)
            data = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
            transcript = recognizer(dict(array=resample_poly(data, 2, 3), sampling_rate=16000),
                                    return_timestamps='word',
                                    generate_kwargs=dict(language='en', task='transcribe', do_sample=False))
            heard = transcript['text']
            spans = word_clock(transcript.get('chunks', []), len(data))
            timed = bool(spans) and words(' '.join(item['text'] for item in spans)) == words(heard)
            exact = same_quantity(row['original_text'], heard)
            yield dict(**clip, wav_sha256=digest, recognized=heard, peak=peak, timing=spans,
                       same_normalized_words=exact, usable_word_clock=timed,
                       passed=exact and timed and peak <= .995)

    write_rows(output, scores(), buffering=1)


def assemble(args, rows):
    from duplex_v2.scene_replay import assemble as assemble_replay

    baseline = json.loads((args.prior_audit / 'summary.json').read_bytes())
    old = pinned_rows(args.prior_audit / 'quality.jsonl', baseline['quality_sha256'])
    fresh = [json.loads(line) for path in sorted(args.shards.glob('rank-*.jsonl'))
             for line in path.read_bytes().splitlines()]
    sources = {row['clip_id']: directory for row, directory in rows}
    if (len(fresh) != len(sources) or {row['clip_id'] for row in fresh} != sources.keys()
            or {row['clip_id'] for row in old} & sources.keys()):
        raise ValueError('Expected a complete, distinct replacement audit')
    with TemporaryDirectory(dir=args.output.parent) as directory:
        stage = Path(directory)
        catalog, audit_dir = stage / 'catalog', stage / 'audit'
        catalog.mkdir()
        audit_dir.mkdir()
        for row in old + fresh:
            name = row['clip_id'] + '.wav'
            link(sources.get(row['clip_id'], args.prior_catalog) / name, catalog / name)
        write_rows(catalog / 'clips.jsonl', [dict(clip_id=row['clip_id'], wav_sha256=row['wav_sha256'])
                                           for row in old + fresh])
        quality = audit_dir / 'quality.jsonl'
        write_rows(quality, old + fresh)
        (audit_dir / 'summary.json').write_text(json.dumps(dict(clips=len(old) + len(fresh),
            quality_sha256=file_hash(quality), rendered_sha256=file_hash(catalog / 'clips.jsonl'))) + '\n')
        result = assemble_replay(args.plan / 'scenes.jsonl', args.plan, catalog, audit_dir, args.output)
    print(json.dumps(dict(replacement_clips=len(fresh), replacement_passed=sum(row['passed'] for row in fresh),
                          **result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'render', 'pilot', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--shard-count', type=int, default=8)
    for name in ('shards', 'prior-audit', 'prior-catalog'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    rows = load_requests(args.plan, args.render, args.pilot)
    if args.snapshot:
        if (args.snapshot.name != '41f01f3fe87f28c78e2fbf8b568835947dd65ed9'
                or args.shard is None or not 0 <= args.shard < args.shard_count):
            parser.error('A numeric audit shard needs the pinned Whisper revision and a valid rank')
        audit(rows[args.shard::args.shard_count], args.snapshot, args.output)
    elif args.shards and args.prior_audit and args.prior_catalog:
        assemble(args, rows)
    else:
        parser.error('Pass a recognition shard or the completed shards and baseline catalog')


if __name__ == '__main__':
    main()
