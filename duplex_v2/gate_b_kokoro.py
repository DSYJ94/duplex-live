"""Render the pinned Gate B prompts with the cached Kokoro CPU runtime."""
from hashlib import file_digest, sha256
import json
from os import environ, link
from pathlib import Path
import wave

if __package__:
    from .gate_b_audio import RATE, load_clip, write_rows
else:
    from gate_b_audio import RATE, load_clip, write_rows


def reusable_clips(directory, requested, pin, *, request_rows=None):
    """Read complete clips whose exact render requests match the destination."""
    prior = json.loads((directory / 'provenance.json').read_text())
    if any(prior[key] != pin[key] for key in ('revision', 'assets', 'code', 'voice_by_role')):
        raise ValueError('Prior render does not match the pinned requests, assets and voices')
    source = None
    if prior['speech_requests_sha256'] != pin['requests_sha256']:
        path = directory / 'requests.jsonl'
        if request_rows is None or not path.is_file():
            raise ValueError('Prior render does not match the pinned requests, assets and voices')
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != prior['speech_requests_sha256']:
            raise ValueError('Prior speech request inventory has changed')
        rows = [json.loads(line) for line in raw.splitlines()]
        source = {row['clip_id']: row for row in rows}
        if len(source) != len(rows):
            raise ValueError('Prior speech requests contain duplicate clip IDs')
    lines = (directory / 'clips.jsonl').read_bytes().splitlines(keepends=True)
    completed = {}
    seen = set()
    for line in lines:
        if not line.endswith(b'\n'):
            break
        row = json.loads(line)
        identity = row['clip_id']
        if identity in seen or identity not in (source if source is not None else requested):
            raise ValueError('Prior render contains a duplicate or unrequested clip')
        seen.add(identity)
        if source is not None and source[identity] != request_rows.get(identity):
            continue
        if 'error' in row:
            continue
        path = directory / f'{identity}.wav'
        try:
            _, digest = load_clip(path)
            with wave.open(str(path), 'rb') as audio:
                frames = audio.getnframes()
        except (OSError, EOFError, ValueError, wave.Error):
            continue
        if digest == row['wav_sha256'] and frames == row['samples']:
            completed[identity] = row
    return completed


def render(requests, assets, output, pin, reuse=None, *, role=None):
    environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    import kokoro
    from kokoro import KModel, KPipeline
    from loguru import logger
    from misaki.espeak import EspeakFallback

    raw = requests.read_bytes()
    if sha256(raw).hexdigest() != pin['requests_sha256']:
        raise ValueError('Speech requests do not match the Gate B pin')
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = {row['clip_id'] for row in rows}
    if len(ids) != len(rows):
        raise ValueError('Speech render requires distinct clip IDs')
    if role is not None:
        rows = [row for row in rows if row['role'] == role]
        if not rows or set(pin['voice_by_role']) != {role}:
            raise ValueError('Role-specific rendering requires exactly one pinned voice')
        ids = {row['clip_id'] for row in rows}
    retained = reusable_clips(reuse, ids, pin, request_rows={row['clip_id']: row for row in rows}) if reuse else {}
    for root, hashes in ((assets, pin['assets']), (Path(kokoro.__file__).parent, pin['code'])):
        for name, expected in hashes.items():
            with (root / name).open('rb') as stream:
                if file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Unexpected Kokoro digest for {name}')

    logger.disable('kokoro')
    torch.set_num_threads(int(environ.get('SLURM_CPUS_PER_TASK', '4')))
    torch.manual_seed(4242)
    weights = assets / 'kokoro-v1_0.pth'
    model = KModel(config=str(assets / 'config.json'), model=str(weights)).eval()
    published = torch.load(weights, weights_only=True, map_location='cpu')
    for group, expected in published.items():
        target = getattr(model, group)
        keys = target.state_dict().keys()
        # The released archive can carry a DataParallel prefix. Only accept
        # the exact key bijection before performing a strict reload.
        if keys != expected.keys() and all(key.startswith('module.') for key in expected):
            unwrapped = {key.removeprefix('module.'): value for key, value in expected.items()}
            if keys == unwrapped.keys():
                expected = unwrapped
        target.load_state_dict(expected, strict=True)
        loaded = target.state_dict()
        if any(not torch.equal(value, loaded[key]) for key, value in expected.items()):
            raise ValueError(f'Nonexact Kokoro weight values in {group}')
    if sum(len(state) for state in published.values()) != 548:
        raise ValueError('Incomplete Kokoro inference weights')
    del published
    pipeline = KPipeline(lang_code='b', model=model)
    if not isinstance(pipeline.g2p.fallback, EspeakFallback):
        raise ValueError('British espeak phonemisation fallback is required')
    voices = {role: torch.load(assets / 'voices' / f'{name}.pt', weights_only=True)
              for role, name in pin['voice_by_role'].items()}

    output.mkdir(exist_ok=False)
    (output / 'requests.jsonl').write_bytes(raw)
    (output / 'provenance.json').write_text(json.dumps(dict(
        renderer='Kokoro v1.0 / Kokoro inference wheel 0.7.16', revision=pin['revision'],
        voice_by_role=pin['voice_by_role'], source=pin['source'], assets=pin['assets'], code=pin['code'],
        speech_requests_sha256=pin['requests_sha256'], seed=4242, closed_api_requests=0,
        reused_clips=len(retained),
        upstream_discloses_closed_provider_audio=True, training_admitted=False), indent=2) + '\n')
    failures = []

    def records():
        for row in rows:
            clip_id = row['clip_id']
            wav = output / f'{clip_id}.wav'
            if clip_id in retained:
                link(reuse / wav.name, wav)
                yield retained[clip_id]
                continue
            try:
                chunks = list(pipeline(row.get('render_text', row['spoken_text']),
                                       voice=voices[row['role']], speed=row.get('speed', 1.0)))
                if not chunks or any(not part.phonemes or part.audio is None for part in chunks):
                    raise ValueError('Missing phonemes or audio')
                audio = torch.cat([part.audio.flatten() for part in chunks])
                if not torch.isfinite(audio).all():
                    raise ValueError('Nonfinite PCM')
                pcm = (audio.clamp(-1, 1) * 32767).round().numpy().astype('<i2')
                with wave.open(str(wav), 'wb') as target:
                    target.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                    target.writeframes(pcm.tobytes())
                _, digest = load_clip(wav)
                yield dict(clip_id=clip_id, wav_sha256=digest, samples=len(pcm),
                           phonemes=[part.phonemes for part in chunks],
                           missing_phonemes=[token.text for part in chunks for token in part.tokens
                                             if any(char.isalnum() for char in token.text) and not token.phonemes],
                           peak=float(audio.abs().max()), clipping=int((audio.abs() > 1).sum()))
            except (ValueError, RuntimeError, AssertionError) as error:
                failures.append(clip_id)
                yield dict(clip_id=clip_id, error=str(error))

    write_rows(output / 'clips.jsonl', records(), buffering=1)
    total = len(rows)
    print(json.dumps(dict(clips=total, rendered=total - len(failures), reused=len(retained), failures=len(failures),
                          independently_verified=False, training_admitted=False)), flush=True)
    if failures:
        raise RuntimeError('Incomplete Gate B speech. Review failed clip rows before assembly.')
