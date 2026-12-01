"""Render reviewed assistant turns with the pinned local Qwen speech service."""
import asyncio
import fcntl
from hashlib import sha256
import json
from os import link
from pathlib import Path
import re
from struct import iter_unpack
from tempfile import TemporaryDirectory
import wave

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.curriculum_teacher import atomic_json
from duplex_v2.gate_b_audio import RATE, load_clip, write_rows
from duplex_v2.retention import file_hash


def synthetic_sources(manifest):
    if manifest.get('schema') != 'duplex-v2-synthetic-assistant-sources-v1':
        raise ValueError('Expected a synthetic assistant source manifest')
    sources = manifest.get('sources')
    if not isinstance(sources, list) or not sources:
        raise ValueError('Expected approved synthetic assistant sources')
    by_id = {}
    for source in sources:
        keys = ('id', 'provider', 'model', 'voice', 'settings_sha256', 'permission_sha256')
        if (not isinstance(source, dict) or set(source) != set(keys)
                or any(not isinstance(source[key], str) or not source[key].strip() for key in keys)
                or source['provider'] not in {'elevenlabs', 'gpt-live', 'gemini-live'}
                or source['id'] in by_id
                or any(not re.fullmatch(r'[a-f0-9]{64}', source[key]) for key in keys[-2:])):
            raise ValueError('Invalid or unapproved synthetic assistant source')
        by_id[source['id']] = source
    return by_id


def studio_voice(studio):
    receipt = json.loads((studio / 'summary.json').read_bytes())
    reference = studio / 'reference.wav'
    if (receipt['schema'] != 'duplex-v2-studio-reference-v1' or not receipt['reference_transcript'].strip()
            or file_hash(reference) != receipt['assistant_voice_reference_sha256']):
        raise ValueError('Studio reference does not match its intake receipt')
    return reference, receipt


def synthetic_reference_voice(reference, receipt, manifest):
    row = json.loads(receipt.read_bytes())
    sources = synthetic_sources(json.loads(manifest.read_bytes()))
    approved = [source for source in sources.values()
                if (row['provider'], row['model'], row['voice_id']) ==
                (source['provider'], source['model'], source['voice'])]
    if (len(approved) != 1 or row['wav_sha256'] != file_hash(reference)
            or not row['submitted_script'].strip() or row['full_scale_samples'] != 0):
        raise ValueError('Synthetic reference does not match its approved voice and render receipt')
    with wave.open(str(reference), 'rb') as audio:
        if ((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE)
                or not 10 * RATE <= audio.getnframes() <= 30 * RATE):
            raise ValueError('Expected a 10–30 second synthetic mono reference at 24 kHz')
    return dict(assistant_voice_reference_sha256=row['wav_sha256'],
                assistant_voice_permission_sha256=approved[0]['permission_sha256'],
                reference_transcript=row['submitted_script'])


async def render_clip(speaker, row, folder):
    import numpy as np

    parts = [part async for part in speaker.frames(row['spoken_text'])]
    data = np.frombuffer(b''.join(parts), dtype='<f4')
    if not len(data) or not np.isfinite(data).all():
        raise ValueError('Speech service emitted empty or non-finite PCM')
    samples = (np.clip(data, -1, 32767 / 32768) * 32768).astype('<i2')
    key = row['clip_id']
    with TemporaryDirectory(dir=folder) as temporary:
        staged = Path(temporary) / 'clip.wav'
        with wave.open(str(staged), 'wb') as writer:
            writer.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            writer.writeframes(samples.tobytes())
        _, digest = load_clip(staged)
        staged.replace(folder / f'{key}.wav')
    atomic_json(folder / 'receipts' / f'{key}.json', dict(row, samples=len(samples), wav_sha256=digest))


def curriculum_requests(plan):
    summary = json.loads((plan / 'summary.json').read_bytes())
    if summary['requires_exact_ami_timing'] is not True:
        raise ValueError('Expected a prepared exact-timing curriculum audio plan')
    rows = pinned_rows(plan / 'speech_requests.jsonl', summary['speech_requests_sha256'])
    if len(rows) != summary['speech_clips'] or len({row['clip_id'] for row in rows}) != len(rows):
        raise ValueError('Incomplete or repeated curriculum speech requests')
    for row in rows:
        expected = sha256(f'{row["role"]}\n{row["spoken_text"]}'.encode()).hexdigest()
        if row['role'] not in {'user', 'assistant'} or row['clip_id'] != expected:
            raise ValueError('Speech request identity differs from its role and text')
    return rows, summary['speech_requests_sha256']


def render_assistant(plan, studio, output, model_pin, open_speaker, concurrency=4, *, shard=None):
    rows, requests_sha = curriculum_requests(plan)
    reference, voice = studio_voice(studio)
    rows = [row for row in rows if row['role'] == 'assistant']
    if not rows or concurrency < 1:
        raise ValueError('Expected assistant speech and positive render concurrency')
    provenance = dict(renderer='Qwen3-TTS Base via local vLLM-Omni', model=model_pin[0], revision=model_pin[1],
                      voice_by_role={'assistant': voice['speaker_id']}, source='studio reference',
                      speech_requests_sha256=requests_sha,
                      assistant_voice_reference_sha256=voice['assistant_voice_reference_sha256'],
                      assistant_voice_permission_sha256=voice['assistant_voice_permission_sha256'],
                      studio_reference_receipt_sha256=file_hash(studio / 'summary.json'))
    total = len(rows)
    rank, world = shard or (0, 1)
    if not 0 <= rank < world <= total:
        raise ValueError('Invalid assistant render shard')
    if world > 1:
        provenance['render_world'] = world
    rows = rows[rank::world]
    output.mkdir(exist_ok=True, mode=0o700)
    record = output / 'provenance.json'
    receipts = output / 'receipts'
    with (output / '.publish.lock').open('a') as publish:
        fcntl.flock(publish, fcntl.LOCK_EX)
        if record.exists():
            if json.loads(record.read_bytes()) != provenance:
                raise ValueError('An existing render has different text, voice or model pins')
        else:
            atomic_json(record, provenance)
        receipts.mkdir(exist_ok=True)
    lock_name = f'.render-{rank:02d}.lock' if world > 1 else '.render.lock'
    with (output / lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows:
            key = row['clip_id']
            receipt = receipts / f'{key}.json'
            if not receipt.exists():
                pending.append(row)
                continue
            saved = json.loads(receipt.read_bytes())
            _, digest = load_clip(output / f'{key}.wav')
            if any(saved[key] != value for key, value in row.items()) or digest != saved['wav_sha256']:
                raise ValueError('Completed assistant clip differs from its receipt')

        async def batches(speaker):
            for start in range(0, len(pending), concurrency):
                await asyncio.gather(*(render_clip(speaker, row, output) for row in pending[start:start+concurrency]))

        if pending:
            with open_speaker(reference, voice) as speaker:
                asyncio.run(batches(speaker))
        result = dict(assistant_clips=total, requests_sha256=requests_sha,
                      provenance_sha256=file_hash(record), training_admitted=False)
        with (output / '.publish.lock').open('a') as publish:
            fcntl.flock(publish, fcntl.LOCK_EX)
            if world > 1:
                done = output / f'render-shard-{rank:02d}.json'
                shard_receipt = dict(assistant_clips=len(rows), rank=rank, world=world,
                                     provenance_sha256=result['provenance_sha256'])
                if not done.exists():
                    atomic_json(done, shard_receipt)
                if json.loads(done.read_bytes()) != shard_receipt:
                    raise ValueError('Assistant render shard differs from its verified clips')
                if not all((output / f'render-shard-{slot:02d}.json').is_file() for slot in range(world)):
                    return dict(result, assistant_clips=len(rows), shard_rank=rank, shard_world=world,
                                all_shards_complete=False)
                for slot in range(world):
                    receipt = json.loads((output / f'render-shard-{slot:02d}.json').read_bytes())
                    expected = dict(shard_receipt, rank=slot, assistant_clips=len(range(slot, total, world)))
                    if receipt != expected:
                        raise ValueError('Assistant render shard receipt mismatch')
            final = output / 'summary.json'
            if not final.exists():
                atomic_json(final, result)
            if json.loads(final.read_bytes()) != result:
                raise ValueError('Assistant render summary differs from its verified clips')
            return result


def combine_voice_clips(plan, assistant, user, output, *, synthetic_manifest=None):
    """Verify both role inventories and publish shared audio with explicit provenance."""
    rows, requests_sha = curriculum_requests(plan)
    assistant_path, user_path = assistant / 'provenance.json', user / 'provenance.json'
    assistant_voice = json.loads(assistant_path.read_bytes())
    user_voice = json.loads(user_path.read_bytes())
    assistant_summary = json.loads((assistant / 'summary.json').read_bytes())
    source_digest = file_hash(synthetic_manifest) if synthetic_manifest is not None else None
    sources = synthetic_sources(json.loads(synthetic_manifest.read_bytes())) if source_digest else {}
    if assistant_voice.get('synthetic_assistant_sources_sha256') != source_digest:
        raise ValueError('Assistant speech must match the approved synthetic source manifest')
    by_role = {role: {row['clip_id'] for row in rows if row['role'] == role} for role in ('assistant', 'user')}
    if (assistant_summary['requests_sha256'] != requests_sha
            or assistant_summary['provenance_sha256'] != file_hash(assistant_path)
            or assistant_summary['assistant_clips'] != len(by_role['assistant'])
            or user_voice['speech_requests_sha256'] != requests_sha or assistant_voice['speech_requests_sha256'] != requests_sha
            or set(user_voice['voice_by_role']) != {'user'} or set(assistant_voice['voice_by_role']) != {'assistant'}
            or user_voice['closed_api_requests'] != 0):
        raise ValueError('Role renders do not match the exact curriculum requests and voice provenance')
    source_user = [json.loads(line) for line in (user / 'clips.jsonl').read_bytes().splitlines()]
    user_rows = {row['clip_id']: row for row in source_user}
    if len(user_rows) != len(source_user) or user_rows.keys() != by_role['user']:
        raise ValueError('User speech ledger does not cover the exact user role requests')
    if {path.stem for path in (assistant / 'receipts').glob('*.json')} != by_role['assistant']:
        raise ValueError('Assistant speech ledger does not cover the exact assistant role requests')
    if output.exists():
        raise FileExistsError(output)

    def clips(folder):
        for row in rows:
            key = row['clip_id']
            source = assistant if row['role'] == 'assistant' else user
            receipt = json.loads((assistant / 'receipts' / f'{key}.json').read_bytes()) if source == assistant else user_rows[key]
            if 'error' in receipt or (source == assistant and any(receipt[name] != value for name, value in row.items())):
                raise ValueError('A rendered clip failed or has different source text')
            identity = {}
            if sources and row['role'] == 'assistant':
                source_id = receipt.get('synthetic_source_id')
                if not isinstance(source_id, str) or source_id not in sources:
                    raise ValueError('Assistant clip uses an unapproved synthetic source')
                identity['synthetic_source_id'] = source_id
            wav = source / f'{key}.wav'
            pcm, digest = load_clip(wav)
            with wave.open(str(wav), 'rb') as reader:
                samples = reader.getnframes()
            if digest != receipt['wav_sha256'] or samples != receipt['samples']:
                raise ValueError('Rendered audio differs from the clip receipt')
            link(wav, folder / wav.name)
            # Kokoro records this before PCM quantization. Keep it identical to
            # the provisional user audit and retain evidence of clipping.
            peak = receipt.get('peak') if source == user else None
            if peak is None:
                peak = max(abs(sample[0]) for sample in iter_unpack('<h', pcm)) / 32768
            yield dict(row, wav_sha256=digest, samples=samples, peak=peak,
                       missing_phonemes=receipt.get('missing_phonemes'), **identity)

    with TemporaryDirectory(dir=output.parent, prefix='.voice-clips-') as temporary:
        staging = Path(temporary) / 'ready'
        staging.mkdir()
        catalog = staging / 'clips.jsonl'
        write_rows(catalog, clips(staging))
        provenance = dict(renderer='separate assistant and user renderers',
                          revision=assistant_voice['revision'] + '+' + user_voice['revision'],
                          voice_by_role=assistant_voice['voice_by_role'] | user_voice['voice_by_role'],
                          source='reviewed curriculum', speech_requests_sha256=requests_sha,
                          assistant_render_provenance_sha256=file_hash(assistant_path),
                          user_render_provenance_sha256=file_hash(user_path),
                          user_renderer_upstream_closed_audio=user_voice.get('upstream_discloses_closed_provider_audio'),
                          clip_catalog_sha256=file_hash(catalog),
                          training_admitted=False)
        if sources:
            provenance['synthetic_assistant_sources_sha256'] = source_digest
            provenance['closed_api_requests'] = assistant_summary.get('closed_api_requests')
            if type(provenance['closed_api_requests']) is not int or provenance['closed_api_requests'] < len(by_role['assistant']):
                raise ValueError('Synthetic render summary must count at least one request per assistant clip')
        else:
            provenance.update(renderer='separate local assistant and user renderers', closed_api_requests=0,
                              assistant_voice_reference_sha256=assistant_voice['assistant_voice_reference_sha256'],
                              assistant_voice_permission_sha256=assistant_voice['assistant_voice_permission_sha256'])
        atomic_json(staging / 'provenance.json', provenance)
        staging.rename(output)
    print(json.dumps(dict(clips=len(rows), training_admitted=False)), flush=True)
