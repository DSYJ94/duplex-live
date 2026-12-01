"""Render one ElevenLabs voice over a sealed, reviewed assistant request roster."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
from os import link
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.curriculum_teacher import atomic_json
from duplex_v2.curriculum_voice import curriculum_requests, synthetic_sources
from duplex_v2.gate_b_audio import RATE, load_clip, spoken_turn
from duplex_v2.live_heldout import ELEVEN_MODEL, load_key
from duplex_v2.retention import file_hash


VOICES = {'charlotte': 'pLbOPegmoa1zxRcFjAVP', 'helena': 'd1PjUBrElTJTH5EkXPZp'}
OUTPUT_FORMAT = 'pcm_24000'
SETTINGS = dict(model_id=ELEVEN_MODEL, output_format=OUTPUT_FORMAT)
SETTINGS_SHA = sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()


def reviewed_requests(reviewed, plan):
    receipt_path = reviewed / 'summary.json'
    receipt_bytes = receipt_path.read_bytes()
    composed = json.loads(receipt_bytes)
    pins = ('original_merge_sha256', 'qualitative_merge_sha256', 'human_ratings_sha256', 'scenes_sha256')
    if (composed.get('training_admitted') is not False
            or any(not re.fullmatch(r'[a-f0-9]{64}', composed.get(key, '')) for key in pins)):
        raise ValueError('Both reviewed merges and their ratings are needed before sending speech requests')
    scenes = pinned_rows(reviewed / 'scenes.jsonl', composed['scenes_sha256'])
    if len(scenes) != composed['episodes'] or len({scene['id'] for scene in scenes}) != len(scenes):
        raise ValueError('Composed curriculum scene coverage changed')
    rows, digest = curriculum_requests(plan)
    expected = {}
    for scene in scenes:
        for turn in scene['turns']:
            if clip := spoken_turn(turn):
                expected[clip['clip_id']] = clip
    if {row['clip_id']: row for row in rows} != expected:
        raise ValueError('Speech requests differ from the reviewed scenes')
    return [row for row in rows if row['role'] == 'assistant'], digest, sha256(receipt_bytes).hexdigest()


def elevenlabs_pcm(text, voice_id, key):
    url = f'https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps?output_format={OUTPUT_FORMAT}'
    body = json.dumps(dict(text=text, model_id=ELEVEN_MODEL)).encode()
    request = Request(url, body, {'xi-api-key': key, 'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=45) as response:
            return base64.b64decode(json.load(response)['audio_base64'], validate=True)
    except HTTPError as error:
        raise RuntimeError(f'ElevenLabs render returned HTTP {error.code}') from None


def render(reviewed, plan, manifest, voice, output, *, workers=4, fetch_pcm=elevenlabs_pcm):
    rows, requests_sha, review_sha = reviewed_requests(reviewed, plan)
    return render_requests(rows, requests_sha, review_sha, manifest, voice, output,
                           workers=workers, fetch_pcm=fetch_pcm)


def render_conditioning(selection, manifest, output, *, workers=4, fetch_pcm=elevenlabs_pcm):
    path = selection / 'charlotte-utterances.jsonl'
    report_path = selection / 'summary.json'
    report = json.loads(report_path.read_bytes())
    payload = path.read_bytes()
    selected = [json.loads(line) for line in payload.splitlines()]
    rows = [{key: row[key] for key in ('clip_id', 'role', 'spoken_text')} for row in selected]
    if (not 300 <= len(rows) == report['charlotte_utterances'] <= 500
            or len({row['clip_id'] for row in rows}) != len(rows)
            or any(row['role'] != 'assistant' or not row['spoken_text'].strip()
                   or row['clip_id'] != sha256(f'assistant\n{row["spoken_text"]}'.encode()).hexdigest()
                   for row in rows)
            or sum(len(row['spoken_text']) for row in rows) != report['voice_characters']):
        raise ValueError('Expected the compact Charlotte conditioning roster')
    return render_requests(rows, sha256(payload).hexdigest(), file_hash(report_path),
                           manifest, 'charlotte', output, workers=workers, fetch_pcm=fetch_pcm)


def render_scene_cues(selection, plan, manifest, output, *, conditioning=None, workers=4,
                      fetch_pcm=elevenlabs_pcm):
    scene_path = selection / 'interaction-scenes.jsonl'
    settings = json.loads((plan / 'summary.json').read_bytes())
    scenes = pinned_rows(scene_path, settings['source_scenes_sha256'])
    if not 1000 <= len(scenes) == settings['scenes'] <= 2000 or any(s['fold'] != 'train' for s in scenes):
        raise ValueError('Expected the selected TRAIN interaction corpus')
    full, _ = curriculum_requests(plan)
    planned = {row['clip_id']: row for row in full if row['role'] == 'assistant'}
    expected, readouts = {}, set()
    for scene in scenes:
        for turn in scene['turns']:
            if turn['role'] == 'assistant' and (clip := spoken_turn(turn)):
                key = clip['clip_id']
                expected[key] = clip
                if turn.get('action') == 'readout':
                    readouts.add(key)
    if expected != planned:
        raise ValueError('Assistant requests differ from the selected scenes')
    cues = [row for key, row in planned.items() if key not in readouts]
    requests_sha = sha256(json.dumps(cues, sort_keys=True).encode()).hexdigest()
    return render_requests(cues, requests_sha, file_hash(scene_path), manifest, 'charlotte', output,
                           workers=workers, fetch_pcm=fetch_pcm, conditioning=conditioning)


def check_clip(receipt, row, voice, wav):
    saved = json.loads(receipt.read_bytes())
    if any(saved.get(field) != value for field, value in row.items()) or saved.get('synthetic_source_id') != voice:
        raise ValueError('Existing clip request or source changed')
    _, digest = load_clip(wav)
    with wave.open(str(wav), 'rb') as audio:
        if digest != saved['wav_sha256'] or audio.getnframes() != saved['samples']:
            raise ValueError('Existing clip differs from its sealed receipt')


def render_requests(rows, requests_sha, review_sha, manifest, voice, output, *, workers, fetch_pcm,
                    conditioning=None):
    manifest_bytes = manifest.read_bytes()
    source = synthetic_sources(json.loads(manifest_bytes)).get(voice)
    if not rows or not source or (source['provider'], source['model'], source['voice'], source['settings_sha256']) != (
            'elevenlabs', ELEVEN_MODEL, VOICES.get(voice), SETTINGS_SHA):
        raise ValueError('ElevenLabs voice, model and settings must match the approved source')
    if not 1 <= workers <= 4:
        raise ValueError('Use between one and four concurrent renders')
    provenance = dict(renderer='ElevenLabs', revision=ELEVEN_MODEL, voice_by_role={'assistant': voice},
                      speech_requests_sha256=requests_sha, reviewed_corpus_sha256=review_sha,
                      synthetic_assistant_sources_sha256=sha256(manifest_bytes).hexdigest())
    reusable = set()
    conditioning_clips = None
    if conditioning is not None:
        conditioning_clips = conditioning / 'charlotte'
        prior = json.loads((conditioning_clips / 'provenance.json').read_bytes())
        if any(prior[key] != provenance[key] for key in (
                'renderer', 'revision', 'voice_by_role', 'synthetic_assistant_sources_sha256')):
            raise ValueError('Conditioning clips use a different Charlotte source')
        audit = json.loads((conditioning / 'waveform-audit.json').read_bytes())
        reusable = {row['clip_id'] for row in audit['metrics'] if row['full_scale'] == 0 and row['rms'] >= 100}
        provenance['conditioning_audit_sha256'] = file_hash(conditioning / 'waveform-audit.json')
    output.mkdir(exist_ok=True, mode=0o700)
    provenance_path = output / 'provenance.json'
    receipts = output / 'receipts'
    with (output / '.render.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if provenance_path.exists():
            if json.loads(provenance_path.read_bytes()) != provenance:
                raise ValueError('Existing render belongs to a different corpus or source')
        else:
            atomic_json(provenance_path, provenance)
        receipts.mkdir(exist_ok=True)
        pending = []
        for row in rows:
            clip_id = row['clip_id']
            wav, receipt = output / f'{clip_id}.wav', receipts / f'{clip_id}.json'
            if clip_id in reusable and not receipt.exists() and not wav.exists():
                original_wav = conditioning_clips / wav.name
                original_receipt = conditioning_clips / 'receipts' / receipt.name
                check_clip(original_receipt, row, voice, original_wav)
                link(original_wav, wav)
                atomic_json(receipt, json.loads(original_receipt.read_bytes()))
            if not receipt.exists():
                if wav.exists():
                    raise ValueError(f'Unsealed speech clip requires inspection: {clip_id}')
                pending.append(row)
                continue
            check_clip(receipt, row, voice, wav)
        if pending:
            key = load_key('ELEVENLABS_API_KEY', 'duplex-elevenlabs')
            if not key:
                raise ValueError('ElevenLabs key is unavailable')

            def render_one(row):
                pcm = fetch_pcm(row['spoken_text'], VOICES[voice], key)
                if not pcm or len(pcm) % 2 or pcm.startswith((b'RIFF', b'ID3')):
                    raise ValueError('Expected raw 24 kHz mono PCM from ElevenLabs')
                clip_id = row['clip_id']
                with TemporaryDirectory(dir=output) as work:
                    staged = Path(work) / f'{clip_id}.wav'
                    with wave.open(str(staged), 'wb') as audio:
                        audio.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                        audio.writeframes(pcm)
                    _, digest = load_clip(staged)
                    staged.replace(output / staged.name)
                    atomic_json(receipts / f'{clip_id}.json', dict(row, synthetic_source_id=voice,
                                wav_sha256=digest, samples=len(pcm) // 2))

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(pending), workers):
                    list(pool.map(render_one, pending[start:start + workers]))
        result = dict(assistant_clips=len(rows), requests_sha256=requests_sha,
                      provenance_sha256=file_hash(provenance_path), closed_api_requests=len(rows),
                      training_admitted=False)
        if conditioning is not None:
            result.update(reused_conditioning_clips=sum(row['clip_id'] in reusable for row in rows),
                          new_api_requests_this_run=len(pending))
        atomic_json(output / 'summary.json', result)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--reviewed', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--voice', choices=VOICES)
    parser.add_argument('--conditioning', type=Path)
    parser.add_argument('--scene-cues', type=Path)
    parser.add_argument('--reuse-conditioning', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.scene_cues:
        if not args.plan or args.reviewed or args.voice or args.conditioning:
            parser.error('--scene-cues requires the matching --plan')
        result = render_scene_cues(args.scene_cues, args.plan, args.manifest, args.out,
                                   conditioning=args.reuse_conditioning, workers=args.workers)
    elif args.conditioning:
        if args.reviewed or args.plan or args.voice or args.reuse_conditioning:
            parser.error('--conditioning selects the compact Charlotte roster on its own')
        result = render_conditioning(args.conditioning, args.manifest, args.out, workers=args.workers)
    else:
        if not all((args.reviewed, args.plan, args.voice)) or args.reuse_conditioning:
            parser.error('A full render needs --reviewed, --plan and --voice')
        result = render(args.reviewed, args.plan, args.manifest, args.voice, args.out, workers=args.workers)
    print(json.dumps(result))
