"""Measure VoiceChat's realtime wire protocol with one bounded local tool."""
import asyncio
import base64
import hashlib
import json
from math import ceil
from pathlib import Path
from time import monotonic
import wave


FRAME_SECONDS = .08
RATE = 24_000
FRAME_BYTES = 3_840
TOOL = {
    'type': 'function', 'name': 'generate_random_number',
    'description': 'Generate one integer within the range provided by the user.',
    'parameters': {'type': 'object', 'properties': {'min': {'type': 'integer'}, 'max': {'type': 'integer'}},
                   'required': ['min', 'max'], 'additionalProperties': False},
}


def fixture_tool_result(event):
    if event.get('name') != TOOL['name'] or not event.get('call_id'):
        return None
    try:
        arguments = json.loads(event['arguments'])
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    if (not isinstance(arguments, dict) or set(arguments) != {'min', 'max'}
            or type(arguments['min']) is not int or type(arguments['max']) is not int
            or arguments != {'min': 1, 'max': 50}):
        return None
    return {'type': 'conversation.item.create', 'item': {
        'type': 'function_call_output', 'status': 'completed', 'call_id': event['call_id'],
        'name': TOOL['name'], 'arguments': json.dumps(arguments), 'output': json.dumps({'result': 37}),
    }}


def prepare_pcm(path):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, always_2d=True, dtype='float32')
    divisor = gcd(rate, RATE)
    mono = resample_poly(audio[:, 0], RATE // divisor, rate // divisor)
    pcm = np.clip(np.rint(mono * 32768), -32768, 32767).astype('<i2').tobytes()
    input_frames = [pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b'\0') for i in range(0, len(pcm), FRAME_BYTES)]
    silence = b'\0' * FRAME_BYTES
    return input_frames, [silence] * 75


async def run(input_audio, out, with_tool, followup_audio=None, tool_delay=0.0):
    import numpy as np
    import websockets

    input_frames, trailing = prepare_pcm(input_audio)
    if not input_frames or len(input_frames) > 700:
        raise ValueError('Expected a bounded prerecorded voice fixture')
    followup = prepare_pcm(followup_audio)[0] if followup_audio is not None else []
    if not 0 <= tool_delay <= 12 or (followup_audio is not None and (not with_tool or not followup or len(followup) > 75)):
        raise ValueError('Expected a bounded timed follow-up to a tool call')
    out.mkdir(exist_ok=False)
    config = {'audio': {'input': {'format': {'type': 'audio/pcm', 'rate': RATE}},
                        'output': {'format': 'pcm16'}}}
    if with_tool:
        config['tools'] = [TOOL]
        config['instructions'] = ('If the user requests a random integer and gives both bounds, '
                                  'call generate_random_number using those bounds before answering. '
                                  'After a tool result, report the number you received.')
    trace = []
    output = bytearray()
    served = set()
    tool_arrived = asyncio.Event()
    replies = []

    def record(event):
        row = dict(event, elapsed_ms=round((monotonic() - started) * 1000, 3))
        if event['type'] == 'response.output_audio.delta':
            raw = base64.b64decode(row.pop('delta'), validate=True)
            samples = np.frombuffer(raw, dtype='<i2').astype('float32') / 32768
            row.update(pcm_bytes=len(raw), active=bool(len(samples) and np.mean(samples ** 2) >= .0001))
            output.extend(raw)
        trace.append(row)

    async with websockets.connect('ws://127.0.0.1:18130/v1/realtime', open_timeout=10) as socket:
        started = monotonic()
        created = json.loads(await asyncio.wait_for(socket.recv(), 10))
        if created.get('type') != 'session.created':
            raise ValueError('VoiceChat did not start a realtime session')
        record(created)
        await socket.send(json.dumps({'type': 'session.update', 'session': config}))
        updated = json.loads(await asyncio.wait_for(socket.recv(), 10))
        record(updated)
        if updated.get('type') != 'session.updated':
            raise ValueError('VoiceChat did not acknowledge the session settings')

        async def feed():
            clock = monotonic()
            tick = 0

            async def send(frame):
                nonlocal tick
                await asyncio.sleep(max(0., clock + FRAME_SECONDS * tick - monotonic()))
                await socket.send(frame)
                tick += 1

            record({'type': 'probe.first_input'})
            for frame in input_frames:
                await send(frame)
            await asyncio.sleep(max(0., clock + FRAME_SECONDS * tick - monotonic()))
            record({'type': 'probe.last_input'})
            if followup:
                for _ in range(75):
                    if tool_arrived.is_set():
                        break
                    await send(trailing[0])
                if tool_arrived.is_set():
                    for _ in range(5):
                        await send(trailing[0])
                    record({'type': 'probe.followup_started'})
                    for frame in followup:
                        await send(frame)
                    await asyncio.sleep(max(0., clock + FRAME_SECONDS * tick - monotonic()))
                    record({'type': 'probe.followup_finished'})
            for frame in trailing + [trailing[0]] * ceil(tool_delay / FRAME_SECONDS):
                await send(frame)
            await asyncio.gather(*replies)
            await socket.send(json.dumps({'type': 'session.close'}))

        async def deliver_fixture(result, call_id):
            await asyncio.sleep(tool_delay)
            await socket.send(json.dumps(result))
            record({'type': 'probe.fixture_receipt', 'call_id': call_id, 'value': 37})

        async def receive():
            async for message in socket:
                event = json.loads(message)
                record(event)
                if event['type'] == 'response.function_call_arguments.done' and with_tool:
                    result = fixture_tool_result(event)
                    if result is not None and event['call_id'] not in served:
                        call_id = event['call_id']
                        served.add(call_id)
                        tool_arrived.set()
                        replies.append(asyncio.create_task(deliver_fixture(result, call_id)))
                if event['type'] in ('session.closed', 'session.end'):
                    return

        try:
            async with asyncio.timeout(100):
                async with asyncio.TaskGroup() as session:
                    session.create_task(feed())
                    session.create_task(receive())
        finally:
            for reply in replies:
                reply.cancel()
            await asyncio.gather(*replies, return_exceptions=True)
    with (out / 'events.json').open('x') as stream:
        json.dump(trace, stream, indent=2)
    with wave.open(str(out / 'response.wav'), 'wb') as audio:
        audio.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        audio.writeframes(output)
    first_input = next(event['elapsed_ms'] for event in trace if event['type'] == 'probe.first_input')
    release = next(event['elapsed_ms'] for event in trace if event['type'] == 'probe.last_input')
    active = [event['elapsed_ms'] for event in trace if event.get('active')]
    after = next((mark - release for mark in active if mark >= release), None)
    receipt = next((e['elapsed_ms'] for e in trace if e['type'] == 'probe.fixture_receipt'), None)
    spoken_followup = next((e['elapsed_ms'] for e in trace if e['type'] == 'probe.followup_finished'), None)
    report = {'input_sha256': hashlib.sha256(Path(input_audio).read_bytes()).hexdigest(),
              'session_update_acknowledged': True, 'tool_configured': with_tool,
              'received_calls': sum(event['type'] == 'response.function_call_arguments.done' for event in trace),
              'verified_fixture_receipts': sum(e['type'] == 'probe.fixture_receipt' for e in trace),
              'fixture_delay_ms': 1000 * tool_delay,
              'followup_completed_before_receipt': spoken_followup is not None and receipt is not None and spoken_followup < receipt,
              'active_packets_after_followup_before_receipt': sum(spoken_followup <= mark < receipt for mark in active)
              if spoken_followup is not None and receipt is not None else None,
              'active_audio_packets': len(active),
              'first_active_after_input_start_ms': active[0] - first_input if active else None,
              'first_active_after_file_end_ms': after, 'file_duration_s': len(input_frames) * FRAME_SECONDS}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
