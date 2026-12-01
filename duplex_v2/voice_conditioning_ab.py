"""Render a matched panel through the room's Qwen3-TTS streaming endpoint."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from time import monotonic
from urllib.parse import urlsplit
import wave

import numpy as np

from duplex_v2.retention import file_hash
from duplex_v2.speech import QwenSpeaker
from duplex_v2.voice_panel import pack

ARMS = ('reference_transcript', 'speaker_embedding')
RATE = 24000


async def render(speaker, text, destination):
    started = monotonic()
    pcm = []
    async for packet in speaker.frames(text):
        samples = np.frombuffer(packet, dtype='<f4')
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError('The streaming speaker returned invalid PCM')
        if not pcm:
            first_ms = 1000 * (monotonic() - started)
        pcm.append(samples)
    if not pcm:
        raise ValueError('The streaming speaker returned no audio')
    audio = np.concatenate(pcm)
    peak = float(np.max(np.abs(audio)))
    if peak < .008 or np.any(np.abs(audio) > 1):
        raise ValueError('The response has silent or out-of-range PCM')
    with wave.open(str(destination), 'wb') as target:
        target.setparams((1, 2, RATE, 0, 'NONE', 'PCM'))
        target.writeframes(np.rint(audio * 32768).clip(-32768, 32767).astype('<i2').tobytes())
    return dict(file=destination.name, sha256=file_hash(destination), start=0, end=len(audio), channel=0,
                first_pcm_ms=first_ms, seconds=len(audio) / RATE, peak=peak,
                rms=float(np.sqrt(np.mean(audio**2))))


async def compare(endpoint, wav, receipt, prompts, output, voice, panel):
    url = urlsplit(endpoint)
    if url.scheme != 'http' or url.hostname != '127.0.0.1' or url.path != '/v1/audio/speech':
        raise ValueError('Use the loopback streaming room endpoint')
    source = json.loads(receipt.read_bytes())
    if source['voice'] != voice or source['full_scale_samples'] != 0 or not 10 <= source['seconds'] <= 30:
        raise ValueError('The panel requires the approved clean voice reference')
    scripts = json.loads(prompts.read_bytes())
    if (len(scripts) != panel['min_prompts']
            or not all(isinstance(script, str) and script.strip() for script in scripts)
            or len(set(scripts)) != len(scripts)):
        raise ValueError('Expected a complete matched script roster')
    identity = dict(sha256=source['wav_sha256'], transcript=source['submitted_script'])
    speakers = {arm: QwenSpeaker(endpoint, wav, identity) for arm in ARMS}
    speakers['speaker_embedding'].request.pop('ref_text')
    speakers['speaker_embedding'].request['x_vector_only_mode'] = True
    output.mkdir(mode=0o700, exist_ok=False)
    all_rows = []
    for arm in ARMS:
        async for _ in speakers[arm].frames('Good afternoon. I can help with that.'):
            pass
    with (output / 'panel.jsonl').open('x', buffering=1) as stream:
        stream.write(json.dumps(dict(arms=ARMS, basis='live_capture')) + '\n')
        for index, text in enumerate(scripts):
            clips = {}
            for arm in ARMS if index % 2 == 0 else reversed(ARMS):
                path = output / f'{index + 1:02d}-{arm}.wav'
                clips[arm] = await render(speakers[arm], text, path)
            row = dict(prompt=text, clips=clips)
            stream.write(json.dumps(row) + '\n')
            all_rows.append(row)
    pack(output / 'panel.jsonl', output / 'blind', panel)
    summary = {arm: dict(utterances=len(all_rows),
                         median_first_pcm_ms=median(row['clips'][arm]['first_pcm_ms'] for row in all_rows),
                         over_peak_limit=sum(row['clips'][arm]['peak'] > .995 for row in all_rows))
               for arm in ARMS}
    (output / 'summary.json').write_text(json.dumps(dict(reference_sha256=identity['sha256'],
        arms=summary, blind_ratings_complete=False), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('endpoint')
    for name in ('reference', 'receipt', 'prompts', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name('sprint.yaml').read_bytes())
    asyncio.run(compare(args.endpoint, args.reference, args.receipt, args.prompts, args.output,
                        'Charlotte', config['voice_panel']))
