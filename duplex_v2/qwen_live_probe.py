"""Bounded QwenCloud Client-mode replay of synthetic Duplex register scenes."""
import asyncio
import base64
import getpass
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import wave
from uuid import uuid4

from duplex_v2.runtime import DelegationCoordinator

ENDPOINT = 'wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/live?model=qwen-audio-3.1-live'
KEYCHAIN_SERVICE = 'duplex-qwen-live'
VOICE_MODEL = 'qwen-audio-4.0-realtime-preview'
WORKERS = ('qwen3-vl:2b-instruct', 'gemma4:e2b')
LIMIT = 115
FRAME_BYTES = 640
PROMPTS = {
    'long': 'Read the numbers one through thirty slowly, one number at a time.',
    'barge': 'Actually, stop counting. Just say the word pineapple.',
    'lookup': 'Please check the inspection code for Cedar Beacon in the register.',
    'ordinary': 'While you wait, what is seven times six?',
    'redirect': 'Actually, check the inspection code for Birch Harbour instead.',
    'again': 'Now please check the inspection code for Cedar Beacon.',
    'cancel': 'Cancel the Cedar Beacon inspection code lookup. Please do not read out the code.',
}
CANCEL_TOOL = dict(type='function', name='cancel_lookup',
                   description='Cancel the active register lookup when the user explicitly tells you to cancel it.',
                   parameters=dict(type='object', properties={'project': {'type': 'string'}},
                                   required=['project'], additionalProperties=False))
LOOKUP_TOOL = dict(CANCEL_TOOL, name='lookup_inspection_code',
                   description='Start an inspection code lookup for this project, or replace the pending lookup '
                               'when the user asks you to check a different project instead.')


def live_endpoint(workspace_id):
    if workspace_id is None:
        return ENDPOINT
    if not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', workspace_id):
        raise ValueError('Expected a Singapore Model Studio workspace ID, without a URL or token')
    return (f'wss://{workspace_id}.ap-southeast-1.maas.aliyuncs.com'
            '/api-ws/v1/live?model=qwen-audio-3.1-live')


def keychain_key(service):
    if sys.platform == 'darwin':
        item = subprocess.run(['/usr/bin/security', 'find-generic-password', '-a', getpass.getuser(),
                               '-s', service, '-w'],
                              capture_output=True, text=True, check=False, timeout=20)
        if item.returncode == 0:
            return item.stdout.strip()
    return ''


def access_key(workspace_id):
    key = os.environ.get('DASHSCOPE_API_KEY', '').strip()
    if not key and workspace_id:
        key = keychain_key(KEYCHAIN_SERVICE)
    if not key:
        raise SystemExit('Hosted replay needs a Singapore Model Studio or QwenCloud API key.')
    return key


def audio_inputs(path):
    inputs = {}
    for name in PROMPTS:
        with wave.open(str(path / (name + '.wav')), 'rb') as clip:
            if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 16000):
                raise ValueError('Expected 16 kHz mono PCM16 synthetic input')
            if not 0 < clip.getnframes() <= 10 * 16000:
                raise ValueError('Expected a short pre-rendered clip per step')
            inputs[name] = clip.readframes(clip.getnframes())
            if len(inputs[name]) != clip.getnframes() * 2 or not any(inputs[name]):
                raise ValueError('Synthetic WAV is truncated or silent')
    return inputs


class CachedWorker:
    """Ask the loopback model to extract the authorised value from supplied fixture facts."""

    def __init__(self, model, delay=0):
        self.model, self.delay = model, delay

    async def ask_async(self, question):
        if self.delay:
            await asyncio.sleep(self.delay)
        return await asyncio.to_thread(lambda: ''.join(self.ask_stream(question)))

    def ask_stream(self, question):
        shape = dict(type='object', properties={'code': {'type': 'string'}}, required=['code'],
                     additionalProperties=False)
        body = json.dumps(dict(model=self.model, stream=False, think=False, format=shape, options={'temperature': 0,
                          'num_predict': 64}, messages=[
            dict(role='system', content='Put the exact supplied two-word inspection code in the JSON code field. '
                 'Use lower case and spell the number. Do not guess.'),
            dict(role='user', content=question),
        ])).encode()
        request = urllib.request.Request('http://127.0.0.1:11434/api/chat', body,
                                         {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=25) as response:
            result = json.load(response)
        if result.get('model') != self.model or result.get('done') is not True:
            raise ValueError('Unexpected local model response')
        parsed = json.loads(result['message']['content'])
        if not isinstance(parsed, dict) or set(parsed) != {'code'} or not isinstance(parsed['code'], str):
            raise ValueError('Expected one structured register value')
        yield parsed['code']


def matches_value(text, value):
    return text.strip().lower().rstrip('.!') == value


class ClientTasks:
    def __init__(self, records, workers=None):
        self.records = records
        self.coordinator = DelegationCoordinator(workers or {name: CachedWorker(name) for name in WORKERS}, WORKERS[0])
        self.active = None
        self.seen = set()

    def dispatch(self, event):
        if event['event_id'] in self.seen:
            return
        self.seen.add(event['event_id'])
        summaries = [item.get('summary', '') for item in reversed(event.get('supplements') or [])]
        summaries.append(event.get('summary') or '')
        for summary in summaries:
            projects = [project for project in self.records if project.casefold() in summary.casefold()]
            if len(projects) == 1:
                break
        else:
            return
        project = projects[0]
        if self.active and self.active['project'] == project:
            return
        value = self.records[project]['inspection code']
        revision = self.coordinator.dispatch(f'The inspection code for {project} is {value}. Return just the code.')
        self.active = dict(project=project, delegation_id=event['delegation_id'], revision=revision, value=value)
        return self.active

    def cancel(self, project):
        if self.active is None or self.active['project'].casefold() != project.casefold():
            return False
        self.coordinator.control({'kind': 'cancel_background_task'})
        self.active = None
        return True

    def result(self, task, result):
        if not self.coordinator.is_current(result) or task != self.active:
            return 'suppressed', None
        if result.error or not matches_value(result.text, task['value']):
            return 'unverified', None
        return 'verified', f"The inspection code for {task['project']} is {task['value']}."


class Replay:
    input_rate = 16000
    voice_model = VOICE_MODEL

    def __init__(self, socket, stream, pcm, records, register_tools=False):
        self.socket, self.pcm, self.stream = socket, pcm, stream
        self.tasks = ClientTasks(records, {model: CachedWorker(model, delay=5) for model in WORKERS})
        self.first_project, self.next_project = records
        self.events = []
        self.audio = bytearray()
        self.input_queue = asyncio.Queue()
        self.start = time.monotonic()
        self.selection = None
        self.calls = set()
        self.register_tools = register_tools
        self.register_calls = set()
        self.last_voice_at = None

    def note(self, kind, **detail):
        event = dict(kind=kind, ms=round(1000 * (time.monotonic() - self.start)), **detail)
        self.events.append(event)
        self.stream.write(json.dumps(event) + '\n')
        self.stream.flush()
        return event

    async def send(self, kind, **detail):
        identity = uuid4().hex
        await self.socket.send(json.dumps(dict(type=kind, event_id=identity, **detail)))
        return identity

    async def input_clock(self):
        clip, offset, sent_samples, done = b'', 0, 0, None
        deadline = time.monotonic()
        while True:
            if offset >= len(clip):
                if done is not None:
                    done.set()
                    done = None
                if not self.input_queue.empty():
                    name, done = self.input_queue.get_nowait()
                    clip, offset = self.pcm[name], 0
                    self.note('synthetic_speech', name=name, input_ms=sent_samples * 1000 // self.input_rate,
                              last_voice_age_ms=None if self.last_voice_at is None else
                              round(1000 * (time.monotonic() - self.last_voice_at)))
                else:
                    clip, offset = b'', 0
            frame_bytes = self.input_rate // 25
            frame = clip[offset:offset+frame_bytes]
            offset += len(frame)
            await self.send('session.input_audio.append',
                            audio=base64.b64encode(frame.ljust(frame_bytes, b'\0')).decode())
            sent_samples += frame_bytes // 2
            deadline += .020
            now = time.monotonic()
            if deadline < now - .04:
                self.note('uplink_clock_slip', late_ms=round(1000 * (now - deadline)))
                deadline = now
            await asyncio.sleep(max(0, deadline - now))

    async def speak(self, name):
        done = asyncio.Event()
        self.input_queue.put_nowait((name, done))
        await done.wait()

    async def adapt_event(self, event):
        return event

    async def read(self):
        async for message in self.socket:
            event = await self.adapt_event(json.loads(message))
            if event is None:
                continue
            kind = event['type']
            if kind == 'session.output_audio.delta':
                pcm = base64.b64decode(event['delta'], validate=True)
                position = len(self.audio) // 2
                self.audio.extend(pcm)
                # A small energy check separates speech packets from zero-valued audio.
                from struct import iter_unpack
                voiced = any(abs(sample) >= 328 for (sample,) in iter_unpack('<h', pcm))
                if voiced:
                    self.last_voice_at = time.monotonic()
                self.note(kind, start_ms=event.get('start_ms'), end_ms=event.get('end_ms'),
                          wav_offset_samples=position, samples=len(pcm)//2, voiced=voiced)
            elif kind in ('session.updated', 'session.started'):
                cfg = event['session']
                self.selection = {key: cfg.get(key) for key in ('id', 'model', 'voice', 'delegation', 'turn_detection')}
                self.note('session.updated', selection=self.selection)
            elif kind == 'session.delegation.created':
                task = self.tasks.dispatch(event)
                self.note(kind, task=task, summary=event.get('summary'))
            elif kind == 'session.event':
                call = event.get('event', {}).get('item', {})
                if call.get('type') != 'function_call' or call.get('name') not in (
                        'cancel_lookup', 'lookup_inspection_code'):
                    continue
                call_id = call.get('call_id')
                if not call_id or call_id in self.calls:
                    continue
                self.calls.add(call_id)
                try:
                    project = json.loads(call.get('arguments', '{}')).get('project')
                except (ValueError, AttributeError):
                    project = None
                if call['name'] == 'lookup_inspection_code' and self.register_tools:
                    task = None
                    if isinstance(project, str) and project.casefold() in {p.casefold() for p in self.tasks.records}:
                        task = self.tasks.dispatch(dict(event_id='tool-' + call_id,
                                                        delegation_id=call_id, summary=project))
                    self.note('registered_lookup_tool', project=project, accepted=task is not None)
                    if task:
                        self.register_calls.add(call_id)
                    else:
                        await self.send('session.item.create', item=dict(type='function_call_output', call_id=call_id,
                                        output=json.dumps({'lookup_started': False})))
                    continue
                if call['name'] != 'cancel_lookup':
                    continue
                retired = isinstance(project, str) and self.tasks.cancel(project)
                self.note('cancel_control', retired=retired, project=project)
                await self.send('session.item.create', item=dict(type='function_call_output', call_id=call_id,
                                output=json.dumps({'cancelled': retired})))
            elif kind in {'session.input_transcript.delta', 'session.output_transcript.delta'}:
                self.note(kind, start_ms=event.get('start_ms'), end_ms=event.get('end_ms'), text=event.get('delta'))
            elif kind in {'session.commentary.appended', 'session.closed', 'error'}:
                self.note(kind, client_event_id=event.get('client_event_id'))
                if kind == 'error':
                    error = event.get('error', {})
                    self.note('provider_error_code', code=error.get('code') if isinstance(error, dict) else None)
                    return

    async def wait(self, condition, label, timeout=12):
        until = time.monotonic() + timeout
        while not condition():
            if self.reader.done():
                self.reader.result()
                raise ValueError('Hosted connection ended during ' + label)
            if self.writer is not None and self.writer.done():
                self.writer.result()
            if time.monotonic() >= until:
                raise TimeoutError(label)
            await asyncio.sleep(.025)

    async def ready(self, project):
        await self.wait(lambda: self.tasks.active and self.tasks.active['project'] == project, 'dispatch ' + project)
        task = self.tasks.active.copy()
        coordinator = self.tasks.coordinator
        await self.wait(lambda: coordinator.pending is not None and coordinator.pending.done(),
                        'backend ready for ' + project, 24)
        result = coordinator.poll()
        if result is None or self.tasks.result(task, result)[0] != 'verified':
            raise ValueError('Expected verified worker answer for ' + project)
        self.note('worker_ready', revision=result.revision, provider=result.provider, project=project)
        return task, result

    async def deliver(self, item):
        task, result = item
        status, content = self.tasks.result(task, result)
        self.note('delivery_decision', status=status, revision=result.revision, provider=result.provider,
                  project=task['project'])
        if task['delegation_id'] in self.register_calls:
            output = {'verified_result': content} if status == 'verified' else {'retired': True}
            await self.send('session.item.create', item=dict(type='function_call_output', call_id=task['delegation_id'],
                            output=json.dumps(output)))
        elif status == 'verified':
            token = await self.send('session.commentary.append', delegation_id=task['delegation_id'], content=content)
            await self.wait(lambda: any(e['kind'] == 'session.commentary.appended' and e['client_event_id'] == token
                                       for e in self.events), 'verified result acknowledgement', 8)
        return status

    async def configure(self):
        await self.send('session.update', session=dict(model=self.voice_model, modalities=['text','audio'],
                            turn_detection={'type':'duplex'}, delegation={'type':'client'},
                            tools=[CANCEL_TOOL, LOOKUP_TOOL] if self.register_tools else [CANCEL_TOOL],
                            instructions='Speak in English with British phrasing. '
                            + ('Use lookup_inspection_code for explicit requests for inspection codes from the register. '
                               if self.register_tools else
                               'Delegate only explicit requests for inspection codes from the register. ')
                            +
                            f'The two project names are {self.first_project} and {self.next_project}. '
                            'Send the exact project name in the task summary and keep talking while the lookup runs. '
                            'If the user asks for the other project instead, dispatch or update the task with that project. '
                            'Use cancel_lookup only for an explicit request to cancel a named register lookup. '
                            'A request to stop speaking or stop counting is a speech instruction, never a tool call. '
                            'Answer arithmetic and counting yourself without delegating. Count slowly when requested. '
                            'Speak only verified codes returned for the current request.'))

    def check_selection(self):
        selected = self.selection
        return (selected.get('model') == self.voice_model and (selected.get('delegation') or {}).get('type') == 'client'
                and (selected.get('turn_detection') or {}).get('type') == 'duplex')

    async def scenario(self):
        self.writer = None
        self.reader = asyncio.create_task(self.read())
        try:
            await self.configure()
            await self.wait(lambda: self.selection is not None, 'session configuration')
            if not self.check_selection():
                raise ValueError('Effective session differs from the duplex Client mode pin')
            self.writer = asyncio.create_task(self.input_clock())
            await self.speak('lookup')
            await self.wait(lambda: self.tasks.active and self.tasks.active['project'] == self.first_project,
                            'initial dispatch')
            self.note('ordinary_during_unfinished_worker', pending=not self.tasks.coordinator.pending.done())
            await self.speak('ordinary')
            first = await self.ready(self.first_project)
            await asyncio.sleep(3)
            selection = self.tasks.coordinator.control(
                {'kind': 'select_background_model', 'provider': WORKERS[1]})
            self.note('switch_requested', provider=selection['provider'])
            await self.speak('redirect')
            replacement = await self.ready(self.next_project)
            if await self.deliver(first) != 'suppressed':
                raise ValueError('Redirect failed to retire previous answer')
            await self.deliver(replacement)
            await asyncio.sleep(4)
            await self.speak('again')
            cancelled = await self.ready(self.first_project)
            await self.speak('cancel')
            await self.wait(lambda: self.tasks.active is None, 'spoken cancellation control')
            if await self.deliver(cancelled) != 'suppressed':
                raise ValueError('Cancel failed to retire completed answer')
            await asyncio.sleep(4)
            await self.speak('long')
            await self.wait(lambda: self.last_voice_at is not None and time.monotonic() - self.last_voice_at < .1,
                            'counting output')
            await self.speak('barge')
            await asyncio.sleep(4)
            self.note('sequence_complete')
        finally:
            for task in (self.reader, self.writer):
                if task is not None:
                    task.cancel()
            await asyncio.gather(*(task for task in (self.reader, self.writer) if task is not None),
                                 return_exceptions=True)
            self.tasks.coordinator.cancel()


def software_evidence(events, *, barge_word='pineapple', ordinary=r'42|forty[- ]two',
                      replacement=r'amber (9|nine)', stale=r'cobalt (7|seven)'):
    """Report a software witness. Audio still needs listening and room measurement."""
    def caption(rows):
        chunks, last = [], None
        for row in rows:
            if row['kind'] != 'session.output_transcript.delta':
                continue
            if last is not None and row['ms'] - last > 1000:
                chunks.append(' ')
            chunks.append(row['text'] or '')
            last = row['ms']
        return ''.join(chunks).lower()

    def after(step, until=None):
        start = next((i for i, event in enumerate(events)
                      if event['kind'] == 'synthetic_speech' and event['name'] == step), None)
        if start is None:
            return ''
        stop = next((i for i in range(start + 1, len(events))
                     if events[i]['kind'] == 'synthetic_speech' and events[i]['name'] == until), len(events))
        return caption(events[start:stop])

    spoken_steps = {event['name']: event for event in events if event['kind'] == 'synthetic_speech'}
    barge = spoken_steps.get('barge', {}).get('last_voice_age_ms')
    ready = [event['provider'] for event in events if event['kind'] == 'worker_ready']
    decisions = [event['status'] for event in events if event['kind'] == 'delivery_decision']
    sessions = [event for event in events if event['kind'] == 'session.updated']
    output = caption(events)
    return dict(sequence_complete=any(event['kind'] == 'sequence_complete' for event in events),
                barge_after_recent_voice_packet=barge is not None and 0 <= barge <= 200,
                barge_requested_word_in_caption=bool(re.search(r'\b'+re.escape(barge_word)+r'\b',
                                                               after('barge', 'lookup'))),
                ordinary_requested_before_worker_completed=any(
                    event['pending'] for event in events if event['kind'] == 'ordinary_during_unfinished_worker'),
                pending_correct_answer_in_caption=bool(re.search(r'\b(?:'+ordinary+r')\b', after('ordinary', 'redirect'))),
                replacement_value_in_caption=bool(re.search(r'\b(?:'+replacement+r')\b', after('redirect', 'again'))),
                stale_value_in_caption=bool(re.search(r'\b(?:'+stale+r')\b', output)),
                client_delivery_decisions=decisions,
                same_session_worker_switch=len(sessions) == 1 and ready[:2] == list(WORKERS),
                acoustic_cutoff_measured=False, training_admitted=False)


async def run(input_audio, output, records, workspace_id=None, *, register_tools=False):
    endpoint = live_endpoint(workspace_id)
    key = access_key(workspace_id)
    from websockets.asyncio.client import connect

    pcm = audio_inputs(input_audio)
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    (output / 'inputs.json').write_text(json.dumps(dict(
        provenance='synthetic-evaluation-only', workers=WORKERS, voice_model=VOICE_MODEL,
        service='Alibaba Model Studio Singapore' if workspace_id else 'QwenCloud Singapore',
        register_tools=register_tools,
        input_pcm_sha256={name: hashlib.sha256(data).hexdigest() for name,data in pcm.items()}), indent=2) + '\n')
    with (output / 'events.jsonl').open('x') as stream:
        async with connect(endpoint, additional_headers={'Authorization': 'Bearer ' + key},
                           open_timeout=10, close_timeout=2, proxy=None) as socket:
            replay = Replay(socket, stream, pcm, records, register_tools=register_tools)
            try:
                async with asyncio.timeout(LIMIT):
                    await replay.scenario()
            finally:
                try:
                    async with asyncio.timeout(2):
                        await replay.send('session.close')
                finally:
                    with wave.open(str(output / 'hosted-voice.wav'), 'wb') as capture:
                        capture.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
                        capture.writeframes(replay.audio)
                    report = software_evidence(replay.events)
                    (output / 'software-evidence.json').write_text(json.dumps(report, indent=2) + '\n')
