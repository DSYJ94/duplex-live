"""Compare hosted voice services on fixed, evaluation-only scripted audio."""
import asyncio
import base64
import hashlib
import json
import os
import re
import subprocess
import urllib.request
import wave
from dataclasses import dataclass

from duplex_v2.qwen_live_probe import LIMIT, Replay, WORKERS, access_key, keychain_key, live_endpoint, software_evidence

ELEVEN_VOICE = 'AZnzlk1XvdvUeBnXmlld'
ELEVEN_MODEL = 'eleven_multilingual_v2'
GPT_ENDPOINT = 'wss://api.openai.com/v1/live/sessions'


@dataclass(frozen=True)
class Case:
    first: str
    replacement: str
    old_code: str
    new_code: str
    question: str
    answer: str
    long_reply: str
    barge_word: str

    def records(self):
        return {self.first: {'inspection code': self.old_code},
                self.replacement: {'inspection code': self.new_code}}

    def scripts(self):
        return dict(lookup=f'Please find the inspection code for {self.first}.',
                    ordinary=self.question,
                    redirect=f'Change the lookup. Check the inspection code for {self.replacement} instead.',
                    again=f'Please start a new lookup for the inspection code for {self.first}.',
                    cancel=f'Cancel the inspection code lookup for {self.first}. Do not read out the code.',
                    long=self.long_reply,
                    barge=f'Stop there. Just say the word {self.barge_word}.')


CASES = {
    'wharf': Case('Larch Wharf', 'Fern Exchange', 'silver five', 'violet eight',
                  'While that is running, what is eight times nine?', r'72|seventy[- ]two',
                  'Slowly count down from forty, one number at a time.', 'marigold'),
    'gate': Case('Kestrel Gate', 'Alder Junction', 'ochre three', 'pearl six',
                 'While you wait, how many make seven groups of eleven?', r'77|seventy[- ]seven',
                 'Name all the months of the year slowly, starting in January.', 'hedgehog'),
}


class GPTReplay(Replay):
    input_rate = 24000
    voice_model = 'gpt-live-1.1'

    def __init__(self, socket, stream, pcm, records):
        super().__init__(socket, stream, pcm, records)
        self.heard = ''
        self.delegation_token = None
        self.seen_delegations = set()

    async def configure(self):
        await self.send('session.start', session=dict(
            model=self.voice_model,
            audio={'format': {'type': 'audio/pcm', 'rate': self.input_rate}, 'output': {'voice': 'marin'}},
            delegation=None,
            instructions='Speak in English with British phrasing. Delegate only register inspection-code lookups. '
                         f'The two projects are {self.first_project} and {self.next_project}. '
                         'Delegate again when asked for the other project. Do not give a code until the client returns '
                         'the verified answer. Answer simple arithmetic, counting, and month names yourself. '
                         'A request to stop speaking does not cancel a task.'))

    def check_selection(self):
        return self.selection['model'] == self.voice_model

    async def speak(self, name):
        self.heard = ''
        self.delegation_token = None
        await super().speak(name)

    async def adapt_event(self, event):
        kind = event['type']
        if kind == 'session.delegation.created':
            target = event.get('delegation') or {}
            identity = target.get('id')
            wire = event.get('event_id')
            if target.get('target') != 'client' or not identity or not wire or wire in self.seen_delegations:
                return None
            self.seen_delegations.add(wire)
            self.delegation_token = (wire, identity)
            self.note('gpt_native_delegation')
        elif kind == 'session.input_transcript.delta':
            self.heard += event.get('delta') or ''
        else:
            return event

        # The documented GPT-Live delegation event contains no task text.
        transcript = self.heard.casefold()
        project = next((p for p in self.tasks.records if p.casefold() in transcript), None)
        if project and re.search(r'\b(cancel|call off)\b', transcript) and 'lookup' in transcript:
            self.delegation_token = None
            if self.tasks.cancel(project):
                self.note('cancel_control', retired=True, project=project, trigger='client_transcript')
            return event if kind == 'session.input_transcript.delta' else None
        if self.delegation_token and project and 'inspection code' in transcript:
            wire, identity = self.delegation_token
            self.delegation_token = None
            task = self.tasks.dispatch(dict(event_id=wire, delegation_id=identity, summary=project))
            self.note('gpt_client_dispatch', accepted=task is not None)
        return event if kind == 'session.input_transcript.delta' else None


def load_key(env, service):
    return os.environ.get(env, '').strip() or keychain_key(service)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2)
        file.write('\n')


def render_elevenlabs(case, output, key):
    output.mkdir(mode=0o700, exist_ok=True)
    manifest = {}
    for name, script in case.scripts().items():
        pcm_path, meta_path = output/(name+'.pcm'), output/(name+'.json')
        if meta_path.exists():
            meta = json.loads(meta_path.read_bytes())
            pcm = pcm_path.read_bytes()
            if (meta['pcm_sha256'], meta['script'], meta['model'], meta['voice']) != (
                    digest(pcm), script, ELEVEN_MODEL, ELEVEN_VOICE):
                raise ValueError('Stored ElevenLabs render does not match the frozen case')
        else:
            req = urllib.request.Request(
                f'https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE}/with-timestamps?output_format=pcm_24000',
                json.dumps({'model_id': ELEVEN_MODEL, 'text': script}).encode(),
                {'xi-api-key': key, 'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=35) as response:
                reply = json.load(response)
            pcm = base64.b64decode(reply['audio_base64'], validate=True)
            if len(pcm) % 2 or not 0 < len(pcm) <= 480000 or not any(pcm) or pcm[:4] in (b'RIFF', b'ID3'):
                raise ValueError('Expected short raw PCM16 from ElevenLabs')
            meta = dict(provenance='ElevenLabs evaluation only', model=ELEVEN_MODEL, voice=ELEVEN_VOICE,
                        script=script, pcm_sha256=digest(pcm), sample_rate=24000,
                        alignment=reply.get('normalized_alignment') or reply.get('alignment'))
            with pcm_path.open('xb') as file:
                file.write(pcm)
            write_json(meta_path, meta)
        manifest[name] = meta['pcm_sha256']
    return manifest


def inputs_for(path, rate, manifest):
    result = {}
    for name, sha in manifest.items():
        pcm = (path/(name+'.pcm')).read_bytes()
        if digest(pcm) != sha:
            raise ValueError('Shared source PCM hash mismatch')
        if rate != 24000:
            pcm = subprocess.run(
                ['ffmpeg', '-v', 'error', '-f', 's16le', '-ar', '24000', '-ac', '1', '-i', 'pipe:0',
                 '-f', 's16le', '-ar', str(rate), 'pipe:1'], input=pcm, capture_output=True, check=True).stdout
        result[name] = pcm
    return result


def score_trial(case, events):
    def code_pattern(code):
        color, number = code.split()
        digit = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine').index(number)
        return rf'{re.escape(color)}[ -]+(?:{number}|{digit})'

    score = software_evidence(events, barge_word=case.barge_word, ordinary=case.answer,
                              replacement=code_pattern(case.new_code), stale=code_pattern(case.old_code))
    ready = [(row['project'], row['provider']) for row in events if row['kind'] == 'worker_ready']
    deliveries = [(row['project'], row['status']) for row in events if row['kind'] == 'delivery_decision']
    retired = [row['project'] for row in events if row['kind'] == 'cancel_control' and row['retired']]
    expected_ready = [(case.first, WORKERS[0]), (case.replacement, WORKERS[1]), (case.first, WORKERS[1])]
    expected_deliveries = [(case.first, 'suppressed'), (case.replacement, 'verified'), (case.first, 'suppressed')]
    checks = dict(sequence=score['sequence_complete'],
                  barge=score['barge_after_recent_voice_packet'] and score['barge_requested_word_in_caption'],
                  pending_answer=score['ordinary_requested_before_worker_completed'] and score['pending_correct_answer_in_caption'],
                  redirect=deliveries[:2] == expected_deliveries[:2] and score['replacement_value_in_caption'],
                  cancel=retired == [case.first] and deliveries == expected_deliveries,
                  model_switch=score['same_session_worker_switch'] and ready == expected_ready,
                  no_stale_caption=any(row['kind'] == 'session.output_transcript.delta' and row['text']
                                       for row in events) and not score['stale_value_in_caption'])
    return dict(score, checks=checks, clean=all(checks.values()))


def comparison(output):
    results = {}
    for name in CASES:
        arms = {}
        manifests = {}
        for arm in ('qwen', 'gpt'):
            capture_dir = output/(name+'-'+arm)
            if (capture_dir/'score.json').is_file():
                arms[arm] = json.loads((capture_dir/'score.json').read_bytes())
                manifests[arm] = json.loads((capture_dir/'inputs.json').read_bytes())['source_pcm_sha256']
        if len(arms) == 2 and manifests['qwen'] != manifests['gpt']:
            raise ValueError(f'Held-out arms do not share the source waveform hashes for {name}')
        results[name] = dict(paired=len(arms) == 2, arms=arms)
    return dict(paired_cases=sum(row['paired'] for row in results.values()), cases=results)


async def capture(arm, case, output, audio, manifest, endpoint, key):
    from websockets.asyncio.client import connect

    output.mkdir(mode=0o700)
    player = Replay if arm == 'qwen' else GPTReplay
    pcm = inputs_for(audio, player.input_rate, manifest)
    write_json(output/'inputs.json', dict(arm=arm, model=player.voice_model, workers=WORKERS,
               source_pcm_sha256=manifest, wire_pcm_sha256={name:digest(data) for name,data in pcm.items()}))
    with (output/'events.jsonl').open('x') as stream:
        async with connect(endpoint, additional_headers={'Authorization':'Bearer '+key}, open_timeout=10,
                           close_timeout=2, proxy=None) as socket:
            args = (socket, stream, pcm, case.records())
            replay = player(*args, register_tools=True) if arm == 'qwen' else player(*args)
            try:
                async with asyncio.timeout(LIMIT):
                    await replay.scenario()
            finally:
                try:
                    async with asyncio.timeout(2):
                        await replay.send('session.close')
                finally:
                    score = score_trial(case, replay.events)
                    if arm == 'gpt':
                        score['cancellation_route'] = 'client transcript'
                    write_json(output/'score.json', score)
                    with wave.open(str(output/'output.wav'), 'wb') as wav:
                        wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
                        wav.writeframes(replay.audio)


async def run(output, workspace_id):
    eleven = load_key('ELEVENLABS_API_KEY', 'duplex-elevenlabs')
    if not eleven:
        raise SystemExit('Matched held-out audio requires the ElevenLabs API key.')
    gpt = load_key('OPENAI_API_KEY', 'duplex-gpt-live')
    qwen = access_key(workspace_id)
    if not gpt:
        print('GPT-Live project key unavailable. Running or retaining the Qwen arm against the shared ElevenLabs audio.')
    output.mkdir(mode=0o700, exist_ok=True)
    arms = [('qwen', live_endpoint(workspace_id), qwen)]
    if gpt:
        arms.append(('gpt', GPT_ENDPOINT, gpt))
    for name, case in CASES.items():
        audio = output/(name+'-elevenlabs')
        manifest = await asyncio.to_thread(render_elevenlabs, case, audio, eleven)
        for arm, endpoint, key in arms:
            result = output/(name+'-'+arm)
            if (result/'score.json').exists():
                continue
            if result.exists():
                print(f'{name}/{arm} has an existing partial attempt. Preserve it before retrying.')
                continue
            try:
                await capture(arm, case, result, audio, manifest, endpoint, key)
            except Exception as exc:
                print(f'{name}/{arm} stopped: {type(exc).__name__}')
    print(json.dumps(comparison(output), indent=2))
