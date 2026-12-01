"""Paced PCM client for the authors' native DuplexOmni WebSocket bridge."""
import asyncio
from collections import Counter
from hashlib import sha256
import json
import math
from time import monotonic
import wave

RATE = 24_000
CHUNK_SECONDS = .480
CHUNK_BYTES = 23_040


def chunks(path):
    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(str(path), 'rb') as reader:
        rate = reader.getframerate()
        frames = reader.getnframes()
        channels = reader.getnchannels()
        if reader.getsampwidth() != 2 or not 0 < frames <= 30 * rate:
            raise ValueError('Expected up to 30 seconds of 16-bit PCM')
        raw = np.frombuffer(reader.readframes(frames), dtype='<i2')
    if raw.size != frames * channels:
        raise ValueError('Incomplete PCM comparison fixture')
    samples = raw.reshape(-1, channels)[:, 0]
    divisor = math.gcd(rate, RATE)
    if rate != RATE:
        samples = resample_poly(samples.astype(np.float32), RATE // divisor, rate // divisor)
    pcm = np.clip(np.rint(samples), -32768, 32767).astype('<i2').tobytes()
    return [pcm[start:start + CHUNK_BYTES].ljust(CHUNK_BYTES, b'\0')
            for start in range(0, len(pcm), CHUNK_BYTES)]


async def replay(input_audio, output, followup_audio=None):
    from aiohttp import ClientSession, ClientTimeout, WSMsgType
    import numpy as np

    previous = chunks(input_audio)
    followup = chunks(followup_audio) if followup_audio else []
    silence = bytes(CHUNK_BYTES)
    output.mkdir(exist_ok=False)
    events, audio = [], bytearray()
    first_active = None
    sends = 0
    followup_start = None
    last_prompt_packet = None
    first_prompt_end = len(previous) * CHUNK_SECONDS

    async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=10)) as session, \
            session.ws_connect('ws://127.0.0.1:8765') as socket:
        # The bridge only answers pings after the author service opens its audio session.
        await socket.send_json({'type': 'ping'})
        async with asyncio.timeout(36):
            while True:
                message = await socket.receive()
                if message.type == WSMsgType.TEXT and message.json().get('type') == 'pong':
                    break
                if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    raise ConnectionError('Native bridge closed before its audio session was ready')
        start = monotonic()

        async def receive():
            nonlocal first_active
            async for message in socket:
                elapsed = monotonic() - start
                if message.type == WSMsgType.BINARY:
                    if len(message.data) != CHUNK_BYTES:
                        raise ValueError('The native bridge changed its 480 ms output quantum')
                    samples = np.frombuffer(message.data, dtype='<i2').astype(np.float32)
                    # Playback arrives as a whole packet. This timestamp describes availability.
                    active = bool(np.any(np.mean(samples.reshape(-1, 240) ** 2, axis=1) >= 500**2))
                    if active and first_active is None:
                        first_active = elapsed
                    events.append(dict(kind='pcm', at_s=elapsed, active=active, sample=len(audio) // 2))
                    audio.extend(message.data)
                elif message.type == WSMsgType.TEXT:
                    event = message.json()
                    events.append(dict(kind=event['type'], at_s=elapsed, payload=event))

        async def send(packet, kind):
            nonlocal sends
            await asyncio.sleep(max(0, start + (sends + 1) * CHUNK_SECONDS - monotonic()))
            sends += 1
            await socket.send_bytes(packet)
            events.append(dict(kind=kind, at_s=monotonic() - start, slot=sends))

        receiver = asyncio.create_task(receive())
        try:
            for frame in previous:
                await send(frame, 'user_pcm_sent')
            last_prompt_packet = monotonic() - start
            if followup:
                for _ in range(math.ceil(12 / CHUNK_SECONDS)):
                    if first_active is not None or receiver.done():
                        break
                    await send(silence, 'quiet_pcm_sent')
                if first_active is not None:
                    followup_start = sends * CHUNK_SECONDS
                    for frame in followup:
                        await send(frame, 'followup_pcm_sent')
            for _ in range(math.ceil(8 / CHUNK_SECONDS)):
                if receiver.done():
                    break
                await send(silence, 'quiet_pcm_sent')
            if receiver.done():
                await receiver
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)

    with wave.open(str(output / 'response.wav'), 'wb') as stream:
        stream.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        stream.writeframes(audio)
    with (output / 'events.jsonl').open('x') as stream:
        for event in events:
            stream.write(json.dumps(event, sort_keys=True) + '\n')
    summary = dict(runtime='authors-native-bridge', client_chunk_ms=480,
                   monotonic_origin_s=start,
                   input_sha256=sha256(input_audio.read_bytes()).hexdigest(),
                   input_nominal_padded_end_s=first_prompt_end, input_last_packet_sent_s=last_prompt_packet,
                   first_active_pcm_s=first_active, followup_slot_started_s=followup_start,
                   followup_sha256=sha256(followup_audio.read_bytes()).hexdigest() if followup_audio else None,
                   events=Counter(event['kind'] for event in events), hardware_capture=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    if first_active is None:
        raise RuntimeError('The native bridge returned no active PCM during the paced replay')
