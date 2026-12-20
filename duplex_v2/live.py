"""Mac loopback transport for live delegation controls."""
import asyncio
from collections import deque
from contextlib import AsyncExitStack, aclosing
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import inspect
import json
import os
from pathlib import Path
import re
import struct
from urllib.parse import urlsplit
from uuid import uuid4

from aiohttp import ClientError, ClientSession, ClientTimeout, WSCloseCode, WSMessage, WSMsgType, web

from duplex_v2.delegation_utility import parse_shadow_followup, shadow_deepen_prompt
from duplex_v2.foreground_contract import (
    MAX_HOLD_MS, PROBE_PAUSE_MS, STAY_SILENT_TOKEN, receipt_text,
    scoped_tool_arguments, turn_request,
)
from duplex_v2.speech import _is_cataphoric_setup
from duplex_v2.providers import foreground_prompt
from duplex_v2.room_services import DEFAULT_ROOM_MINUTES, room_seconds
from duplex_v2.runtime import DelegationCoordinator, background_task_question
from duplex_v2.speech import PartialTurnEndpoint, PreparedSpeech, _OPEN_TURN_WORDS, foreground_events, split_complete_sentences
from duplex_v2.transport import start_relay
from duplex_v2.worker_math import CALCULATE, CONGRUENCES, tool_answer


_MID_HOLD_MS = 960
_SERVICE_HEALTH_INTERVAL_SECONDS = 10


def _accepts_kwarg(fn, name):
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind == inspect.Parameter.VAR_KEYWORD or p.name == name for p in params)


async def room_inputs(socket, rtc_frames):
    if rtc_frames is None:
        async for message in socket:
            yield message, False
        return
    control = asyncio.create_task(socket.receive())
    media = asyncio.create_task(rtc_frames.get())
    try:
        while True:
            await asyncio.wait((control, media), return_when=asyncio.FIRST_COMPLETED)
            if control.done():
                message = control.result()
                if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING, WSMsgType.ERROR):
                    return
                yield message, False
                control = asyncio.create_task(socket.receive())
            if media.done():
                generation, pcm = media.result()
                yield WSMessage(WSMsgType.BINARY, pcm, generation), True
                media = asyncio.create_task(rtc_frames.get())
    finally:
        for task in (control, media):
            task.cancel()
        await asyncio.gather(control, media, return_exceptions=True)


_RECORD_VALUE = re.compile(
    r"(?:(?:please|actually)[, ]+)*(?:(?:can|could|would) you )?"
    r"(?:check|look up|retrieve|what is) (?:the )?([\w -]{1,185}?)(?:,? please)?[.!? ]*", re.IGNORECASE)
_REGISTER_ENTRY = re.compile(
    r"(?:(?:please|actually)[, ]+)*(?:(?:can|could|would) you )?"
    r"(?:check|look up|retrieve) (?:the )?(?:shared )?register entry"
    r"(?: for (?:project )?([\w -]{1,100}?))?(?:,? please)?(?:[.!?]+\s*(.*)|\s*)", re.IGNORECASE)
_DELEGATE = re.compile(r"(?:please )?ask the background model(?:[:,])? (?:to )?(.+)", re.IGNORECASE)
_STOP_REQUEST = re.compile(
    r"(?:(?:actually|please|no|just|never mind)[, ]+)*(?:(?:cancel|stop|drop|forget) "
    r"(?:that|the|this) (?:(?:current|pending|background) )?(?:lookup|look up|task|search|request)"
    r"|stop looking (?:that|it) up)(?:,? please)?[.!? ]*", re.IGNORECASE)
_STOP_REFERENCE = re.compile(
    r"(?:(?:actually|please|just|never mind)[, ]+)*(?:"
    r"(?:cancel|drop) (?:that|it)(?:,? please)?[.!? ]*|"
    r"i no longer need (?:the (?:lookup|register|search) result|the result from the (?:register|search))"
    r"(?:,? please)?[.! ]*)",
    re.IGNORECASE)
_STOP_NAMED_LOOKUP = re.compile(
    r"(?:(?:actually|please|just)[, ]+)*(?:cancel|stop|drop) the ([\w -]{1,100}?) "
    r"(?:lookup|search)(?:,? please)?[.!? ]*", re.IGNORECASE)
_RECORD_REDIRECT = re.compile(
    r"(?:(?:actually|sorry)[, ]+)?(?:(?:make|change|switch) (?:that|it|the lookup)(?: to)? "
    r"|(?:i meant|try) )([\w -]{1,100}?)(?: instead)?(?:,? please)?[.!? ]*|"
    r"(?:actually|sorry)[, ]+([\w -]{1,100}?) instead(?:,? please)?[.!? ]*|"
    r"(?:(?:please|actually)[, ]+)*(?:i (?:need|want|would like)|(?:get|check|look up)) "
    r"the (?:result|lookup) for ([\w -]{1,100}?) (?:rather than|instead of) [\w -]{1,100}[.! ]*",
    re.IGNORECASE)
_RECORD_DETAIL = re.compile(r"(?:(for|i mean|i meant|it is|it's) )?([\w -]{1,100}?)[.!? ]*", re.IGNORECASE)
_FULL_REGISTER_REDIRECT = re.compile(r"(?:actually|sorry)[, ]+(.+?) instead[.!? ]*", re.IGNORECASE)
_CONFIRM_CANCEL = re.compile(r"yes(?:[, ]+please)?[.! ]*", re.IGNORECASE)
_KEEP_LOOKUP = re.compile(r"(?:no(?:[, ]+thanks)?|keep (?:it|the lookup) running)[.! ]*", re.IGNORECASE)
_DEFERRAL_BRIDGE = re.compile(
    r"^(?:(?:sure|okay|ok|right|certainly|of course|alright|all right|got it|understood|on it)[,.!]?\s+)?"
    r"(?:i(?:['’]ll| will)|let me|i am going to|i'm going to)\s+"
    r"(?:get that started|work that out|calculate that|run those numbers|"
    r"get back to you|look into (?:that|this|it)|check (?:on )?(?:that|this|it)|"
    r"find (?:that )?out|dig into (?:that|this|it)|ask the background model|pass (?:that|this|it) on)\b[^?!]*[.!]?$",
    re.IGNORECASE,
)
_ECHO_DIGITS = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
    '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
}


def _is_assistant_echo(transcript, last_spoken, elapsed_s, *, max_window_s=4.5):
    """Detect speaker-to-mic self-echo of the assistant's just-played utterance."""
    if not last_spoken or elapsed_s > max_window_s:
        return False
    heard = [_ECHO_DIGITS.get(w, w) for w in re.findall(r"[a-z0-9]+", transcript.casefold())]
    spoken = [_ECHO_DIGITS.get(w, w) for w in re.findall(r"[a-z0-9]+", last_spoken.casefold())]
    if len(heard) < 2 or len(spoken) < 2:
        return False
    if len(heard) <= len(spoken):
        for i in range(len(spoken) - len(heard) + 1):
            if spoken[i:i + len(heard)] == heard:
                return True
    return SequenceMatcher(None, ' '.join(heard), ' '.join(spoken), autojunk=False).ratio() >= 0.78
_SILENCE_CMD_RE = re.compile(
    r"\b(?:stay|keep|be|remain)\s+(?:completely\s+)?(?:silent|quiet)\b"
    r"|\bstop\s+(?:talking|speaking|replying|responding)\b"
    r"|\b(?:do\s+not|don't)\s+(?:respond|reply|speak|talk|answer|say\s+anything)\b"
    r"|\bmute(?:\s+yourself)?\b"
    r"|\bshut\s+up\b"
    r"|\bonly\s+(?:speak|talk|reply|respond|answer)\s+(?:when|after|if|once)\b"
    r"|\bwait\s+until\s+i\s+say\b"
    r"|\bhold\s+(?:your\s+)?(?:reply|response)\b"
    r"|\bsay\s+nothing(?:\s+at\s+all)?\b",
    re.I,
)
_SILENCE_CUE_RE = re.compile(
    r"\b(?:until|unless|when|after|once)\s+(?:i\s+say|you\s+hear(?:\s+me\s+say)?)(?:\s*,\s*|\s+)(?:the\s+(?:word|keyword|code\s+word|magic\s+word|phrase)\s+)?(?:(?:um|uh|er)(?:\s*,\s*|\s+))?([\"']?)([A-Za-z0-9][A-Za-z0-9'-]{0,30}(?:\s+(?!(?:okay|ok|please|alright|right|thanks|and|then|so)\b)[A-Za-z0-9'-]{1,20}){0,2})\1(?=\s*(?:[.,!?;:]|(?:okay|ok|please|alright|right|thanks|and|then|so)\b|$))",
    re.I,
)
_REASON_CUE_RE = re.compile(
    r"\b(?:keyword|code\s+word|magic\s+word|wake\s+word|phrase|word)\s+[\"']?([A-Za-z0-9][A-Za-z0-9'-]{1,30})[\"']?"
    r"|\buntil\s+(?:the\s+user|you|i)\s+(?:says?|hear(?:s)?)\s+(?:the\s+(?:word|keyword|phrase)\s+)?[\"']?([A-Za-z0-9][A-Za-z0-9'-]{1,30})[\"']?",
    re.I,
)
_NON_CUE_WORDS = frozenset({'the', 'a', 'an', 'it', 'that', 'this', 'something', 'anything', 'again', 'me', 'you'})


def _extract_cue_from_reason(reason):
    """Extract wake cue from a stay_silent tool reason string, or None."""
    if not reason or not isinstance(reason, str):
        return None
    match = _REASON_CUE_RE.search(reason)
    if not match:
        return None
    cue = (match.group(1) or match.group(2) or '').strip(" \"'.,!?;:")
    if not cue or cue.casefold() in _NON_CUE_WORDS:
        return None
    return cue


def _extract_silence_cue(text):
    """Extract literal wake cue from a conditional-silence command, or None."""
    if not text or not _SILENCE_CMD_RE.search(text):
        return None
    match = _SILENCE_CUE_RE.search(text)
    if not match:
        return None
    cue = ' '.join(match.group(2).strip().split())
    if not cue or len(cue) < 2 or cue.casefold() in _NON_CUE_WORDS:
        return None
    return cue


def _pcm_frame_voiced(pcm_bytes, level=0.0095):
    """Pure-NumPy RMS voice activity probe matching browser MIC_HOLD_LEVEL (zero ML model)."""
    import numpy as np

    if not pcm_bytes or len(pcm_bytes) % 4 != 0:
        return False
    samples = np.frombuffer(pcm_bytes, dtype='<f4')
    if samples.size == 0:
        return False
    return float(np.sqrt(np.mean(samples * samples))) >= level


def _phonetic_norm(word):
    w = re.sub(r"[^a-z0-9]", "", word.casefold())
    return w.replace("ph", "f").replace("j", "g").replace("y", "i")


def _matches_wake_cue(text, cue):
    """Whole-word case-insensitive match (plus phonetic similarity for single >=5-char cues)."""
    if not text or not cue:
        return False
    if re.search(rf"\b{re.escape(cue)}\b", text, re.I):
        return True
    cue_norm = _phonetic_norm(cue)
    if ' ' not in cue.strip() and len(cue_norm) >= 5:
        for word in re.findall(r"[a-z0-9]+", text.casefold()):
            if SequenceMatcher(None, _phonetic_norm(word), cue_norm, autojunk=False).ratio() >= 0.78:
                return True
    return False


_CANCEL_CONFIRM_SECONDS = 8
_RESUME_WINDOW_S = 1.2
_RESUME_FRAMES = 150


def _record_key(name):
    # The ASR emits American spellings. Accept spelling variants only when
    # they identify one complete, unambiguous record name.
    return re.sub(r"\bharbour\b", "harbor", ' '.join(name.casefold().split()).removeprefix('the '))


def _field_key(name):
    return re.sub(r'^[^a-z0-9]+|[^a-z0-9]+$', '', _record_key(name).replace('_', ' ').replace('-', ' '))


def resolve_spoken_field(name, fields):
    """Return one canonical register field name, or leave uncertain speech unresolved."""
    key = _field_key(name)
    exact = [field for field in fields if _field_key(field) == key]
    if exact:
        return exact[0] if len(exact) == 1 else None
    compact = re.sub(r'[^a-z0-9]', '', key)
    if len(compact) < 4:
        return None
    observed = {
        'chaction code': 'inspection code',
        'traction code': 'inspection code',
        'section code': 'inspection code',
        'action code': 'inspection code',
    }
    spoken_words = {word for word in key.split() if len(word) >= 4}
    candidates = []
    for field in fields:
        normal = _field_key(field)
        other = re.sub(r'[^a-z0-9]', '', normal)
        similarity = SequenceMatcher(None, compact, other, autojunk=False).ratio()
        if observed.get(key) == normal:
            similarity = 1.0
        shared_word = bool(spoken_words & {word for word in normal.split() if len(word) >= 4})
        candidates.append((similarity, shared_word, field))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return None
    best_score, best_shared, best_field = candidates[0]
    threshold = .75 if len(compact) >= 7 and best_shared else .86
    if best_score < threshold:
        return None
    if len(candidates) > 1 and best_score - candidates[1][0] < .15:
        return None
    return best_field


def resolve_spoken_project(name, projects):
    """Return one canonical register name, or leave uncertain speech unresolved."""
    key = re.sub(r'^[^a-z0-9]+|[^a-z0-9]+$', '', _record_key(name))
    observed = {
        'cela beacon': 'cedar beacon',
        'sidabon': 'cedar beacon',
        'bird harbor': 'birch harbor',
        'bird harb': 'birch harbor',
        'bird arbor': 'birch harbor',
        'burt harbor': 'birch harbor',
        'bert harbor': 'birch harbor',
        'birt harbor': 'birch harbor',
    }

    def mentions_other(target_project):
        for other in projects:
            if other == target_project:
                continue
            other_key = _record_key(other)
            if other_key in key or any(alias in key for alias, target in observed.items() if target == other_key):
                return True
        return False

    exact = [project for project in projects if _record_key(project) == key]
    if exact:
        return exact[0] if len(exact) == 1 else None
    prefixed = [project for project in projects
                if key.startswith(_record_key(project) + ' ') and not mentions_other(project)]
    if len(prefixed) == 1:
        return prefixed[0]
    compact = re.sub(r'[^a-z0-9]', '', key)
    if len(compact) < 7:
        return None

    def sounds(value):
        return re.sub(r'([a-z])\1+', r'\1', re.sub('[aeiouy]', '', value.translate(
            str.maketrans({'c': 'k', 'q': 'k', 'z': 's', 'd': 't', 'p': 'b'}))))

    candidates = []
    for project in projects:
        normal = _record_key(project)
        other = re.sub(r'[^a-z0-9]', '', normal)
        similarity = SequenceMatcher(None, compact, other, autojunk=False).ratio()
        alias_match = observed.get(key) == normal or (
            any(key.startswith(alias + ' ') and target == normal for alias, target in observed.items())
            and not mentions_other(project)
        )
        if alias_match:
            similarity = 1.0
        elif similarity >= .72 and sounds(compact) == sounds(other):
            similarity = max(.87, similarity)
        candidates.append((similarity, project))
    candidates.sort(reverse=True)
    if (not candidates or candidates[0][0] < .86
            or len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .10):
        return None
    return candidates[0][1]


def _record_value(text, fields):
    value = _RECORD_VALUE.fullmatch(text)
    if value is None:
        return None
    subject = value[1]
    if (field := _record_key(subject)) in fields:
        return field, ''
    for match in reversed(list(re.finditer(r" (?:for|of) (?:project )?", subject, re.IGNORECASE))):
        if (field := _record_key(subject[:match.start()])) in fields:
            return field, subject[match.end():]
    return None


def _record_request(text, fields):
    """Recognise exact configured fields or an explicit register request."""
    if entry := _REGISTER_ENTRY.fullmatch(text):
        name = entry[1] or ''
        if value := _record_value(entry[2] or '', fields):
            field, named_again = value
            if not named_again or not name or _record_key(named_again) == _record_key(name):
                return field, named_again or name
        return None, name
    return _record_value(text, fields)


def _unresolved_register_name(text, records, fields, *, pending):
    if not records:
        return False
    correction = _FULL_REGISTER_REDIRECT.fullmatch(text) if pending else None
    request = _record_request(correction[1] if correction else text, fields)
    if request is not None:
        name = request[1]
    elif pending and (match := _RECORD_REDIRECT.fullmatch(text) or _STOP_NAMED_LOOKUP.fullmatch(text)):
        name = next(group for group in match.groups() if group is not None)
    else:
        return False
    return bool(name and resolve_spoken_project(name, records) is None)


def spoken_request(text, pending_projects=(), *, pending_task=False, record_fields=('inspection code',),
                   pending_field='inspection code', pending_project=None):
    """Recognise explicit live controls, including a separately spoken follow-up."""
    initial, *followup = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)
    if _STOP_REQUEST.fullmatch(initial) or (pending_task and _STOP_REFERENCE.fullmatch(initial)):
        return 'cancel', (followup[0] if followup else '')
    if pending_task and pending_project and (named := _STOP_NAMED_LOOKUP.fullmatch(initial)):
        if _record_key(named[1]) == _record_key(pending_project):
            return 'cancel', (followup[0] if followup else '')
    if delegated := _DELEGATE.match(text):
        return 'delegate', delegated[1]
    if pending_projects and (correction := _FULL_REGISTER_REDIRECT.fullmatch(text)):
        requested = _record_request(correction[1], record_fields)
        if requested and requested[0] and requested[1]:
            field, name = requested
            matches = [project for project in pending_projects if _record_key(project) == _record_key(name)]
            if len(matches) == 1:
                return 'redirect', (field, matches[0])
    if _record_request(text, record_fields) is not None:
        return 'lookup', text
    if pending_projects and (redirect := _RECORD_REDIRECT.fullmatch(text)):
        name = _record_key(next(group for group in redirect.groups() if group is not None))
        matches = [project for project in pending_projects if _record_key(project) == name]
        if len(matches) == 1:
            return 'redirect', (_record_key(pending_field), matches[0])
    return 'foreground', text


@dataclass
class ForegroundDraft:
    identity: tuple
    parts: asyncio.Queue
    task: asyncio.Task | None = None
    audio: PreparedSpeech | None = None
    claimed: bool = False
    unpunctuated: bool = False
    register_revision: int | None = None

    def matches(self, epoch, text, history):
        return (self.identity == (epoch, text, history)
                or self.unpunctuated and self.identity == (epoch, text.removesuffix('?'), history))

    def cancel(self):
        if self.task is not None:
            self.task.cancel()
        if self.audio is not None:
            self.audio.cancel()


def _normalised_origins(origins):
    permitted = set()
    for origin in origins or ():
        if not isinstance(origin, str):
            raise ValueError('Allowed origin must be an explicit origin URL')
        parsed = urlsplit(origin)
        if (parsed.scheme not in {'http', 'https'} or not parsed.netloc
                or parsed.username or parsed.password
                or f'{parsed.scheme}://{parsed.netloc}' != origin):
            raise ValueError(f'Invalid WebSocket allowed origin: {origin!r}')
        permitted.add(origin)
    return frozenset(permitted)


# Provisional speech threshold in 80 ms frames and natural pause in ms.
def _speech_is_current(epoch, revision, continuing, capture_epoch, live_revision,
                       capturing, probe_epoch, paused_at):
    """Only a pending probe can preserve existing playback across capture epochs."""
    if revision is not None and revision != live_revision:
        return False
    if continuing is not None:
        return capturing and epoch == capture_epoch and paused_at == continuing
    return epoch == probe_epoch or (not capturing and epoch == capture_epoch)


SPEECH_EAGERNESS_PRESETS = {"low": (15, 1440), "medium": (10, 1120), "high": (6, 800)}


def application(providers, selected, speaker=None, listener=None, records=None, audit=None, *,
                lookup_delay=0, foreground=None, acoustic_endpoint=None, prevoice=False, partial_release=False,
                model_register=False, trial_identity=None, model_turns=False, allowed_origins=(),
                listener_replicas=(), reserve_listener=False, webrtc_microphone=False, turn_relay=None,
                webrtc_replies=False, prosody_tags=False, s1_micro_tools=False, shadow_s2=False,
                voice_bank=None, natural_persona=False, track_b_engine=None, track_b_speaker=None,
                neural_vad=None, silero_vad_onnx=None, audio_router=None, speech_eagerness="medium"):
    if speech_eagerness not in SPEECH_EAGERNESS_PRESETS:
        raise ValueError("Invalid speech eagerness")
    if voice_bank is not None and speaker is None:
        speaker = voice_bank.speaker_for(voice_bank.default_voice)
    if (prosody_tags or s1_micro_tools or shadow_s2 or natural_persona) and not model_turns:
        raise ValueError('Prosody tags, S1 micro-tools, speculative shadow S2, and natural persona require streamed model turns')
    permitted_origins = _normalised_origins(allowed_origins)
    if not 0 <= lookup_delay <= 10 or (lookup_delay and records is None):
        raise ValueError('A bounded lookup delay is only available for the test register')
    record_fields = frozenset(_record_key(field) for item in (records or {}).values() for field in item)
    dedicated_foreground = foreground is not None
    if foreground is None:
        foreground = providers[selected]
    if model_register and (not dedicated_foreground or not records or not hasattr(foreground, 'foreground_register')):
        raise ValueError('Model register trials need a dedicated tool-capable foreground and a register')
    semantic_endpoint = getattr(listener, 'semantic_endpoint', False)
    if acoustic_endpoint is not None and (listener is None or semantic_endpoint):
        raise ValueError('The AMI endpoint requires a non-endpointing microphone recognizer')
    if prevoice and (speaker is None or not getattr(listener, 'partial_endpoint', None)):
        raise ValueError('Prepared speech requires a speaker and the incremental ASR listener')
    if partial_release and (not getattr(listener, 'partial_endpoint', None) or acoustic_endpoint is not None):
        raise ValueError('The partial endpoint requires incremental ASR and an independent endpoint trial')
    if model_turns and (not dedicated_foreground or not hasattr(foreground, 'foreground_turn_stream')
                        or not getattr(listener, 'partial_endpoint', None)
                        or any((partial_release, acoustic_endpoint, prevoice, model_register, semantic_endpoint))):
        raise ValueError('Foreground turn decisions require dedicated S1 and incremental ASR without other endpoint policies')
    if webrtc_microphone and not model_turns:
        raise ValueError('The WebRTC microphone requires streamed foreground turns')
    if webrtc_replies and (not webrtc_microphone or speaker is None):
        raise ValueError('WebRTC replies require a WebRTC microphone and a speaker')
    if turn_relay is not None and not webrtc_microphone:
        raise ValueError('TURN requires a WebRTC microphone room')
    if webrtc_microphone:
        from duplex_v2.rtc_media import OpusReplyEncoder, RoomOpusPeer
    replicas = (listener, *listener_replicas)
    listener_slots = None
    if reserve_listener or listener_replicas:
        if (listener is None or len({id(replica) for replica in replicas}) != len(replicas)
                or any(getattr(replica, 'semantic_endpoint', False) != semantic_endpoint
                       or bool(getattr(replica, 'partial_endpoint', None)) != bool(getattr(listener, 'partial_endpoint', None))
                       for replica in replicas)):
            raise ValueError('Room ASR replicas must be distinct and use the same recognition protocol')
        listener_slots = deque(enumerate(replicas, start=1))
    sockets = set()

    async def index(_):
        return web.FileResponse(Path(__file__).with_name("live.html"),
                                headers={"Cache-Control": "no-store"})

    async def connect(request):
        origin = request.headers.get("Origin", "")
        loopback_ok = (request.host.startswith(("127.0.0.1:", "localhost:"))
                       and origin == f"http://{request.host}")
        explicit_ok = origin in permitted_origins and urlsplit(origin).netloc == request.host
        if not (loopback_ok or explicit_ok):
            raise web.HTTPForbidden()
        if listener_slots is None:
            return await serve_connection(request, listener)
        if not listener_slots:
            raise web.HTTPServiceUnavailable(text='All live rooms are in use. Try again shortly.')
        slot, replica = listener_slots.popleft()
        try:
            return await serve_connection(request, replica, slot)
        finally:
            listener_slots.append((slot, replica))

    async def serve_connection(request, listener, asr_slot=None):
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=16_384)
        await socket.prepare(request)
        from evals.recovery_worker import RecordWorld
        live = DelegationCoordinator(providers, selected, RecordWorld(records) if records is not None else None,
                                     lookup_delay=lookup_delay)
        session_eagerness = speech_eagerness
        ready_payload = {"speech_eagerness": session_eagerness,
                         "eagerness_options": list(SPEECH_EAGERNESS_PRESETS),
                         "kind": "ready", "selected": selected, "providers": list(providers),
                         "speaker": (speaker is not None or track_b_speaker is not None),
                         "microphone": listener is not None,
                         "semantic_endpoint": semantic_endpoint, "acoustic_endpoint": acoustic_endpoint is not None,
                         "partial_endpoint": partial_release,
                         "model_turns": model_turns,
                         "webrtc_microphone": webrtc_microphone,
                         "webrtc_replies": webrtc_replies,
                         "webrtc_turn": turn_relay is not None,
                         "model_register": model_register,
                         "candidate_identity": trial_identity,
                         "lookup_delay_ms": round(lookup_delay * 1000)}
        active_voice = voice_bank.default_voice if voice_bank is not None else None
        active_speaker = voice_bank.speaker_for(active_voice) if voice_bank is not None else speaker
        if prosody_tags:
            ready_payload["prosody_tags"] = True
        if s1_micro_tools:
            ready_payload["s1_micro_tools"] = True
        if shadow_s2:
            ready_payload["shadow_s2"] = True
            if audio_router is not None:
                ready_payload["audio_router"] = True
        if natural_persona:
            ready_payload["natural_persona"] = True
        if voice_bank is not None:
            ready_payload["voices"] = list(voice_bank.names)
            ready_payload["active_voice"] = active_voice
            ready_payload["voice_catalog"] = voice_bank.metadata()
        active_track = "track_b" if track_b_engine is not None else "track_a"
        track_b_pcm_chunks = []
        track_a_vad_chunks = []
        track_b_audio_history = deque(maxlen=6)
        track_b_voiced_frames = 0
        track_b_quiet_frames = 0
        track_b_probed_at_voiced = 0
        track_b_pause_task = None
        track_b_probe_committed_epoch = -1
        vad_gate = None
        if neural_vad or (neural_vad is None and track_b_engine is not None):
            from duplex_v2.vad import SpeechActivityGate
            vad_gate = SpeechActivityGate(onnx_path=silero_vad_onnx)
            ready_payload["neural_vad"] = vad_gate.backend
        if track_b_engine is not None:
            ready_payload["track_b_available"] = True
            ready_payload["active_track"] = active_track
            if track_b_speaker is not None:
                ready_payload["track_b_residual_talker"] = True
        await socket.send_json(ready_payload)
        sequence = speech_id = 0
        client_playing_speech_id = 0
        capture_epoch = 0
        speech = turn = shadow_task = None
        readout_task = None
        draft = drafted_epoch = None
        retry_after_resume = True
        capture = recognition = None
        pause_task = pause_span = held_probe = None
        deferred_register_epoch = None
        observe_endpoint = None
        partial_endpoint = None
        ended_at = None
        preceding = []
        preceding_frames = 0
        capture_tail = False
        dialogue_history = deque(maxlen=8)
        aligned_speech = {}
        speech_started_text = {}
        last_assistant_spoken = ('', -1e9)
        background_event = asyncio.Event()
        frame_count = 0
        capture_started_at = 0.0
        speech_enabled = False
        handling_control = False
        pending_barge_cut = False
        speech_epoch = 0
        active_speech_probe_epoch = None
        mute_policy = dict(
            armed=False, cue=None, armed_epoch=-1,
            disarmed_epoch=-1, disarmed_cue=None, revision=0,
        )
        rtc_frames = asyncio.Queue(maxsize=4) if webrtc_microphone else None
        rtc_preroll = deque(maxlen=5)
        rtc_peer = None
        rtc_generation = 0
        rtc_config = None
        rtc_expires = 0
        clock = asyncio.get_running_loop()
        session = uuid4().hex
        opened = clock.time()

        def trace(kind, **fields):
            if audit is not None:
                audit(dict(kind=kind, session=session, server_epoch=capture_epoch,
                           server_ms=round((clock.time() - opened) * 1000, 3), **fields))

        trace('session_opened', lookup_delay_ms=round(lookup_delay * 1000), initial_provider=selected,
              dedicated_foreground=dedicated_foreground,
              asr_partials=bool(getattr(listener, 'partial_endpoint', None)),
              prevoice=prevoice,
              model_register=model_register,
              model_turns=model_turns,
              candidate_identity=trial_identity,
              partial_endpoint=partial_release,
              acoustic_endpoint_sha256=acoustic_endpoint.identity if acoustic_endpoint is not None else None,
              **({'asr_replica_slot': asr_slot} if asr_slot is not None else {}))

        def running(task):
            return task is not None and not task.done()

        def retire_readout():
            if running(readout_task):
                readout_task.cancel()

        def cancel_shadow(reason):
            nonlocal shadow_task
            if running(shadow_task):
                shadow_task.cancel()
                trace('shadow_s2_cancelled', reason=reason)
            shadow_task = None

        async def sections(value):
            if isinstance(value, str):
                yield value
            else:
                async for section in value:
                    yield section

        def current_speech(epoch, revision, continuing=None):
            paused = (track_b_voiced_frames if active_track == "track_b" else
                      partial_endpoint.last_voice if partial_endpoint is not None and partial_endpoint.quiet > 0
                      else None)
            return _speech_is_current(epoch, revision, continuing, capture_epoch, live.revision,
                                      capture is not None, active_speech_probe_epoch, paused)

        async def speak(text, identity, revision, epoch, prepared=None, continuing=None):
            nonlocal sequence, last_assistant_spoken, client_playing_speech_id
            spoken_sections = []
            first_spoken_text = None
            try:
                if not current_speech(epoch, revision, continuing):
                    return
                channel = rtc_peer.reply_channel if webrtc_replies and rtc_peer is not None else None
                if webrtc_replies and (channel is None or channel.readyState != 'open'):
                    return
                encoder = OpusReplyEncoder(identity) if webrtc_replies else None

                def send_opus(packets):
                    nonlocal sequence
                    for packet in packets:
                        if channel.readyState != 'open' or channel.bufferedAmount > 8192:
                            raise ConnectionError('The WebRTC reply channel is unavailable or backed up')
                        channel.send(packet)
                        if sequence == first_sequence:
                            trace('first_opus_sent', speech_id=identity, sequence=sequence, revision=revision)
                        sequence += 1

                first_sequence = sequence
                client_playing_speech_id = identity
                await socket.send_json({"kind": "speech_started", "id": identity, "revision": revision,
                                        "capture_epoch": epoch, **({'continuing': True} if continuing else {})})
                trace('speech_started', speech_id=identity, revision=revision)
                boundaries = {}
                if continuing is None:
                    aligned_speech[identity] = boundaries
                    if len(aligned_speech) > 4:
                        aligned_speech.pop(next(iter(aligned_speech)))
                spoken_sections = []
                due = clock.time()
                samples = text_offset = 0
                async for section in sections(text):
                    before = samples
                    if continuing is None and revision is None and identity not in speech_started_text:
                        speech_started_text[identity] = section
                        if len(speech_started_text) > 4:
                            speech_started_text.pop(next(iter(speech_started_text)))
                    if continuing is None and first_spoken_text is None:
                        first_spoken_text = section
                    if prepared is not None and not samples and prepared.text == section:
                        trace('foreground_prevoice_committed', speech_id=identity)
                        stream = prepared.frames()
                    else:
                        if prepared is not None and not samples:
                            await prepared.close()
                        turn_speaker = (
                            track_b_speaker
                            if (active_track == "track_b" and track_b_speaker is not None)
                            else (active_speaker or track_b_speaker)
                        )
                        stream = turn_speaker.frames(section)
                    async with aclosing(stream) as frames:
                        async for frame in frames:
                            if not current_speech(epoch, revision, continuing):
                                return
                            await asyncio.sleep(max(0, due - clock.time()))
                            if not current_speech(epoch, revision, continuing):
                                return
                            frame_samples, remainder = divmod(len(frame), 4)
                            if remainder or not 1 <= frame_samples <= 1920:
                                raise ValueError('Expected at most 80 ms of 24 kHz float PCM')
                            sent = sequence
                            if encoder is not None:
                                send_opus(encoder.append(frame, sequence))
                            else:
                                sequence += 1
                                await socket.send_bytes(struct.pack("<II", identity, sent) + frame)
                            if encoder is None and not samples:
                                trace('first_pcm_sent', speech_id=identity, sequence=sent, revision=revision,
                                      packet_samples=frame_samples)
                            elif encoder is None and samples < 4 * 1920:
                                trace('startup_pcm_sent', speech_id=identity, sequence=sent, revision=revision,
                                      packet_samples=frame_samples, preceding_samples=samples)
                            first_packet = not samples
                            samples += frame_samples
                            if first_packet:
                                due = clock.time() - .060 + frame_samples / 24_000
                            else:
                                due = max(due + frame_samples / 24_000, clock.time() - .060)
                    if samples == before:
                        raise ValueError("Synthesis returned no audio for the text section")
                    if not current_speech(epoch, revision, continuing):
                        return
                    if continuing is None:
                        # Offsets refer to the readout sections joined by one space.
                        spoken_sections.append(section)
                        text_offset += len(section) + bool(text_offset)
                        boundaries[text_offset] = (samples, section)
                        await socket.send_json({"kind": "speech_alignment", "id": identity,
                                                "sample": samples, "offset": text_offset})
                if encoder is not None and current_speech(epoch, revision, continuing):
                    send_opus(encoder.finish(sequence))
                    await socket.send_json({"kind": "speech_media_end", "id": identity,
                                            "next_sequence": sequence, "samples": samples})
                if natural_persona and current_speech(epoch, revision, continuing):
                    await socket.send_json({"kind": "speech_audio_complete", "id": identity})
                await asyncio.sleep(max(0, due - clock.time()) + .24)
                if continuing is None and aligned_speech.pop(identity, None) is not None:
                    speech_started_text.pop(identity, None)
                    if spoken_sections:
                        dialogue_history.append(('assistant', ' '.join(spoken_sections)))
            except Exception:
                await socket.send_json({"kind": "speech_failed", "id": identity, "revision": revision})
            finally:
                if continuing is None:
                    heard_back = ' '.join(spoken_sections) if spoken_sections else (first_spoken_text or '')
                    if heard_back:
                        last_assistant_spoken = (heard_back, clock.time())
                if prepared is not None:
                    await prepared.close()

        def offer_speech(text, revision=None, *, prepared=None, continuing=None):
            nonlocal speech, speech_id, speech_epoch, active_speech_probe_epoch
            if mute_policy['armed']:
                return False
            if speech_enabled and text and current_speech(capture_epoch, revision, continuing):
                active_speech_probe_epoch = None
                speech_epoch = capture_epoch
                speech_id += 1
                speech = asyncio.create_task(speak(text, speech_id, revision, capture_epoch, prepared, continuing))
                if prepared is not None:
                    # Also close a producer if cancellation lands before speak() first runs.
                    speech.add_done_callback(lambda _: prepared.cancel())
                return True
            return False

        async def cut_speech():
            nonlocal active_speech_probe_epoch, pending_barge_cut, client_playing_speech_id
            active_speech_probe_epoch = None
            pending_barge_cut = False
            client_playing_speech_id = 0
            if running(speech):
                speech.cancel()
                await asyncio.gather(speech, return_exceptions=True)
            await socket.send_json({"kind": "speech_retired", "id": speech_id})
            if speech_id:
                trace('speech_retired', speech_id=speech_id)

        record_clarification = None
        cancel_confirmation = None

        def awaiting_cancel(started_at=None):
            nonlocal cancel_confirmation
            if cancel_confirmation is None:
                return False
            revision, deadline = cancel_confirmation
            observed_at = clock.time() if started_at is None else started_at
            if revision == live.revision and live.pending is not None and observed_at < deadline:
                return True
            cancel_confirmation = None
            return False

        def cancel_background(source):
            nonlocal record_clarification, cancel_confirmation, pending_goal
            cancel_shadow('cancel_background')
            record_clarification = None
            cancel_confirmation = None
            pending_goal = None
            retire_readout()
            retired = live.revision if live.pending is not None else None
            reply = live.control({'kind': 'cancel_background_task'})
            trace('background_retired', revision=reply['revision'], retired_revision=retired,
                  reason='cancel', source=source)
            return reply

        pending_field = 'inspection code'
        pending_record = None
        pending_goal = None

        def exact_project(name):
            matches = [project for project in records or () if _record_key(project) == _record_key(name)]
            return matches[0] if len(matches) == 1 else None

        def route_spoken(text, *, pending=True):
            in_progress = pending and live.pending is not None
            projects = records if in_progress and live.record_task is not None else ()
            action, target = spoken_request(text, projects, pending_task=in_progress or bool(record_clarification),
                                            record_fields=record_fields, pending_field=pending_field,
                                            pending_project=pending_record[1] if projects and pending_record else None)
            if action == 'foreground' and record_clarification and (detail := _RECORD_DETAIL.fullmatch(text)):
                known_field, known_project = record_clarification
                marker, value = detail.groups()
                key = _record_key(value)
                if known_project and key in record_fields:
                    return 'lookup', (key, known_project)
                if known_field and (marker or exact_project(value) is not None):
                    return 'lookup', (known_field, value)
            return action, target

        def discard_draft(reason):
            nonlocal draft
            if draft is not None:
                draft.cancel()
                trace('foreground_draft_discarded', reason=reason, draft_epoch=draft.identity[0])
                draft = None

        def draft_partial(text, epoch, input_samples):
            nonlocal draft, drafted_epoch, pending_barge_cut
            if capture is None or epoch != capture_epoch:
                return
            text = text.strip()
            if (pending_barge_cut and text
                    and not _is_assistant_echo(text, last_assistant_spoken[0], clock.time() - last_assistant_spoken[1])):
                pending_barge_cut = False
                asyncio.create_task(cut_speech())
            if model_turns:
                partial_endpoint.partial(text, input_samples, True)
                scan_pause()
                return
            action, _ = route_spoken(text)
            if partial_endpoint is not None:
                partial_endpoint.partial(text, input_samples, action == 'foreground')
            if model_register and (not prevoice or live.pending is not None or record_clarification or awaiting_cancel()):
                discard_draft('register_state_changed')
                return
            if not model_register and not hasattr(foreground, 'foreground_stream'):
                return
            history = tuple(dialogue_history)
            identity = (epoch, text, history)
            if draft is not None and (not draft.matches(epoch, text, history)
                                      or model_register and draft.register_revision != live.revision):
                discard_draft('asr_changed')
            unpunctuated = prevoice and partial_endpoint is not None and partial_endpoint.can_prepare()
            if (drafted_epoch == epoch or action != 'foreground'
                    or len(text.split()) < 3 or not (unpunctuated or text.endswith(('.', '?', '!')))):
                return
            drafted_epoch = epoch
            current = ForegroundDraft(identity, asyncio.Queue(), unpunctuated=unpunctuated,
                                      register_revision=live.revision if model_register else None)

            def prepare(section):
                if (draft is current and not current.claimed and capture_epoch == epoch
                        and speech_enabled and 0 < len(section) <= 160):
                    current.audio = PreparedSpeech(active_speaker, section)
                    trace('foreground_prevoice_started', draft_epoch=epoch)

            async def collect():
                first = True
                prefix = ""
                collecting = prevoice
                try:
                    async with aclosing(foreground.foreground_stream(foreground_prompt(text), history=history)) as stream:
                        async for part in stream:
                            if first:
                                trace('first_foreground_draft_delta', draft_epoch=epoch)
                                first = False
                            current.parts.put_nowait(part)
                            if collecting:
                                prefix += part
                                complete, _ = split_complete_sentences(prefix)
                                if complete:
                                    prepare(complete[0])
                                collecting = not complete and len(prefix) <= 160
                    if collecting:
                        prepare(prefix.strip())
                except Exception as error:
                    current.parts.put_nowait(error)
                finally:
                    current.parts.put_nowait(None)

            async def collect_register():
                # Choosing an operation is read-only here. Final recognition owns all routing and speech.
                operation, value = await foreground.foreground_register(text, history=history)
                if operation == 'answer' and live.revision == current.register_revision:
                    prepare(value)
                return operation, value

            trace('foreground_draft_started', draft_epoch=epoch, unpunctuated=unpunctuated)
            draft = current
            current.task = asyncio.create_task(collect_register() if model_register else collect())
            if model_register:
                # An invalidated draft may fail before the final consumer sees it.
                current.task.add_done_callback(lambda task: None if task.cancelled() else task.exception())

        async def foreground_deltas(text, history, buffered):
            if buffered is not None:
                emitted = False
                while (item := await buffered.get()) is not None:
                    if isinstance(item, Exception):
                        if emitted:
                            raise item
                        break
                    emitted = True
                    yield item
                if emitted:
                    return
            async with aclosing(foreground.foreground_stream(foreground_prompt(text), history=history)) as stream:
                async for part in stream:
                    yield part

        def background_ready(task, revision, provider):
            if task.cancelled():
                trace('background_wait_cancelled', revision=revision, provider=provider)
                return
            result = task.result()
            trace('background_ready', revision=revision, provider=provider, failed=result.error is not None,
                  verified_record=result.receipt is not None)

        async def start_background(question, *, source, general=None):
            nonlocal pending_field, pending_record, record_clarification, pending_goal
            cancel_shadow('start_background')
            retired = live.revision if live.pending is not None else None
            retire_readout()
            clarification, record_clarification = record_clarification, None
            # Only the internal spoken router can supply a parsed field/project pair.
            lookup = question if isinstance(question, tuple) else None
            if general is None and records and isinstance(question, str):
                lookup = _record_request(question.strip(), record_fields)
            if lookup is not None:
                field_key, name = lookup
                if clarification and field_key and not name:
                    _, name = clarification
                project = exact_project(name)
                fields = [key for key in records.get(project, {}) if _record_key(key) == field_key]
                if len(fields) != 1:
                    if live.pending is not None or live.record_task is not None:
                        await socket.send_json(cancel_background(source))
                    if project is None and field_key is not None:
                        answer = "Which project should I check?"
                        record_clarification = (field_key, '')
                        trace('register_project_clarification', source=source, named=bool(name))
                    elif not name:
                        answer = "Which project should I check?"
                    elif field_key is None:
                        answer = "Which field in the register should I check?"
                        if project and isinstance(question, str):
                            entry = _REGISTER_ENTRY.fullmatch(question.strip())
                            if entry is not None and not entry[2]:
                                record_clarification = (None, project)
                    elif field_key == 'inspection code':
                        answer = "I couldn't verify an inspection code for that project."
                    else:
                        answer = "I couldn't verify that register field for the named project."
                    await socket.send_json({"kind": "foreground_result", "text": answer})
                    offer_speech(answer)
                    return
                pending_field, = fields
                if live.pending is not None and live.record_task is not None and pending_record == (pending_field, project):
                    answer = "I'm already checking that register entry."
                    await socket.send_json({"kind": "foreground_result", "text": answer})
                    offer_speech(answer)
                    return
                pending_record = pending_field, project
                pending_goal = None
                revision = live.dispatch_lookup(project, pending_field)
                provider = 'Record lookup'
            else:
                revision = live.dispatch(question)
                pending_goal = general if general is not None else question
                provider = live.selected
            if retired is not None:
                trace('background_retired', revision=revision, retired_revision=retired, reason='replaced')
            trace('background_started', revision=revision, provider=provider, source=source)

            def _on_background_done(task):
                background_event.set()
                if audit is not None:
                    background_ready(task, revision, provider)

            live.pending.add_done_callback(_on_background_done)
            await socket.send_json({"kind": "background_started", "revision": revision,
                                    "provider": provider})

        async def model_register_turn(text, history, epoch, explicit_lookup):
            nonlocal draft
            revision = live.revision
            pending = pending_record if live.pending is not None and live.record_task is not None else None
            operation = value = prepared = None
            if (draft is not None and draft.identity == (epoch, text, history) and not explicit_lookup
                    and live.pending is None and draft.register_revision == revision):
                current = draft
                draft = None
                try:
                    operation, value = await current.task
                    prepared, current.audio = current.audio, None
                    trace('foreground_register_draft_committed', operation=operation)
                except Exception as error:
                    trace('foreground_register_draft_failed', error=type(error).__name__)
                finally:
                    current.cancel()
            else:
                discard_draft('final_register_mismatch')
            try:
                if await complete_register_turn(text, history, epoch, explicit_lookup, revision, pending,
                                                operation, value, prepared):
                    prepared = None
            finally:
                if prepared is not None:
                    prepared.cancel()

        async def complete_register_turn(text, history, epoch, explicit_lookup, revision, pending,
                                         operation, value, prepared):
            nonlocal cancel_confirmation
            if operation is None:
                operation, value = await foreground.foreground_register(text, history=history, pending=pending)
            if epoch != capture_epoch or revision != live.revision:
                return
            trace('foreground_register_decision', operation=operation)
            if operation == 'answer':
                answer = "I couldn't verify that register request." if explicit_lookup else value
            else:
                field, project = map(_record_key, value)
                same_record = pending and (field, project) == tuple(map(_record_key, pending))
                matches = [fields for name, fields in records.items() if _record_key(name) == project]
                authorised = len(matches) == 1 and sum(_record_key(key) == field for key in matches[0]) == 1
                if operation == 'replace_lookup' and same_record:
                    trace('foreground_register_duplicate')
                    answer = "I'm already checking that register entry." if explicit_lookup else None
                elif operation == 'cancel_lookup' and same_record:
                    classify = getattr(foreground, 'register_cancel_intent', None)
                    intent = await classify(text) if classify is not None else 'unclear'
                    if epoch != capture_epoch or revision != live.revision:
                        return
                    trace('foreground_register_cancel_intent', intent=intent)
                    if intent == 'continue':
                        answer = "I couldn't verify that register request." if explicit_lookup else None
                    else:
                        cancel_confirmation = (revision, clock.time() + _CANCEL_CONFIRM_SECONDS)
                        trace('register_cancel_confirmation_requested', revision=revision)
                        answer = 'Should I cancel the lookup?'
                elif authorised and (operation == 'lookup_record' and live.pending is None
                                     or operation == 'replace_lookup' and pending):
                    await start_background((field, project), source='microphone')
                    return
                else:
                    answer = "I couldn't verify that register request."
            if answer is None:
                _, answer = await foreground.foreground_register(
                    text, history=history, pending=pending, allow_tools=False)
                if epoch != capture_epoch or revision != live.revision:
                    return
            trace('foreground_text_ready')
            await socket.send_json({"kind": "foreground_result", "text": answer})
            return epoch == capture_epoch and revision == live.revision and offer_speech(answer, prepared=prepared)

        async def run_track_b_turn(pcm_chunks, epoch, *, committed=True):
            """Bypass ASR and stream raw 24 kHz mic PCM through Track B Audio-Native Thinker-Talker."""
            nonlocal active_speech_probe_epoch, pending_barge_cut, track_b_probe_committed_epoch
            nonlocal track_b_probed_at_voiced
            import inspect
            from threading import Thread
            import numpy as np

            barge_was_pending = pending_barge_cut

            def _resume_barge_if_needed():
                nonlocal active_speech_probe_epoch, pending_barge_cut
                if barge_was_pending or pending_barge_cut:
                    pending_barge_cut = False
                    # Keep the playing task's original epoch valid until cut_speech
                    # or offer_speech replaces it, even after a rejected probe.
                    return True
                return False

            if not pcm_chunks:
                if not committed:
                    return
                if _resume_barge_if_needed():
                    await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                return
            wav_24k = np.frombuffer(b"".join(pcm_chunks), dtype="<f4")
            if wav_24k.size == 0:
                if not committed:
                    return
                if _resume_barge_if_needed():
                    await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                return
            if vad_gate is not None and not vad_gate.has_speech(wav_24k, sample_rate_hz=24_000):
                if not committed:
                    return
                trace("vad_non_speech_rejected", track="track_b", backend=vad_gate.backend)
                had_barge = _resume_barge_if_needed()
                await socket.send_json({"kind": "foreground_silent", "reason": "vad_non_speech", "source": "track_b"})
                if had_barge:
                    await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                return

            action = "speak"
            parts = []
            delegate_query = None
            meta = {}
            tail = ""
            played = False
            released_probe = False
            q: asyncio.Queue = asyncio.Queue()
            tts_q: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()
            kwargs = {"sample_rate_hz": 24_000}
            try:
                sig = inspect.signature(track_b_engine.respond_stream_from_pcm)
                if "audio_history" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["audio_history"] = list(track_b_audio_history)
            except (TypeError, ValueError):
                pass

            def _produce():
                try:
                    for ev in track_b_engine.respond_stream_from_pcm(wav_24k, **kwargs):
                        loop.call_soon_threadsafe(q.put_nowait, ev)
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("error", exc))
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            async def _queued_sections():
                while (section := await tts_q.get()) is not None:
                    yield section

            async def _commit_probe_if_needed(reason_action):
                nonlocal released_probe, track_b_probe_committed_epoch
                if not committed and not released_probe:
                    if epoch != capture_epoch or capture is None:
                        return False
                    released_probe = True
                    track_b_probe_committed_epoch = epoch
                    await release_capture(epoch, f"track_b_native_{reason_action}")
                    track_b_pcm_chunks.clear()
                return epoch == capture_epoch

            async def _enqueue_clause(section):
                nonlocal played, pending_barge_cut, active_speech_probe_epoch
                if not section.strip() or epoch != capture_epoch:
                    return
                if not played:
                    if not await _commit_probe_if_needed(action):
                        return
                    if pending_barge_cut:
                        pending_barge_cut = False
                        active_speech_probe_epoch = None
                        await cut_speech()
                    played = offer_speech(_queued_sections())
                if played:
                    tts_q.put_nowait(section)

            Thread(target=_produce, daemon=True).start()
            audio_embeds = None
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    kind, payload = item
                    if kind == "error":
                        raise payload
                    if epoch != capture_epoch:
                        continue
                    if kind == "floor_action":
                        action = payload
                    elif kind == "text_delta" and payload:
                        parts.append(payload)
                        # Probes are provisional even when the first delta ends a sentence.
                        if committed and action in ("speak", "backchannel"):
                            complete, tail = split_complete_sentences(
                                tail + payload, stream=True, first_clause=not played
                            )
                            for section in complete:
                                await _enqueue_clause(section)
                    elif kind == "delegate_query" and payload:
                        delegate_query = str(payload).strip()
                    elif kind == "meta":
                        meta_raw = dict(payload)
                        audio_embeds = meta_raw.pop("audio_embeds", None)
                        meta = meta_raw
                if epoch != capture_epoch:
                    return
                if action == "wait":
                    if not committed:
                        trace("track_b_floor_wait", committed=False, **meta)
                        await socket.send_json({"kind": "foreground_hold", "source": "track_b", **meta})
                    else:
                        trace("track_b_floor_wait", committed=True, **meta)
                        had_barge = _resume_barge_if_needed()
                        await socket.send_json({"kind": "foreground_hold", "source": "track_b", **meta})
                        if had_barge:
                            await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                    return
                spoken = "".join(parts).strip()
                if not committed:
                    if action == "backchannel" and spoken and not pending_barge_cut:
                        offer_speech(spoken[:48], continuing=track_b_voiced_frames)
                        return
                    if action != "speak" or not spoken or track_b_quiet_frames < SPEECH_EAGERNESS_PRESETS[session_eagerness][0]:
                        if action == "speak" and spoken:
                            # Permit a fresh decision on the longer pause, once per voice span.
                            track_b_probed_at_voiced = 0
                        trace("track_b_probe_deferred_to_commit", floor_action=action,
                              quiet_frames=track_b_quiet_frames)
                        return
                    tail = spoken
                if action == "stay_silent":
                    if not await _commit_probe_if_needed("stay_silent"):
                        return
                    if audio_embeds is not None:
                        track_b_audio_history.append((audio_embeds, STAY_SILENT_TOKEN))
                    trace("track_b_floor_silent", **meta)
                    had_barge = _resume_barge_if_needed()
                    await socket.send_json({"kind": "foreground_silent", "source": "track_b", **meta})
                    if had_barge:
                        await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                    return
                if action == "delegate" and delegate_query:
                    if not await _commit_probe_if_needed("delegate"):
                        return
                    bridge = spoken or "Let me check that for you now."
                    if audio_embeds is not None:
                        track_b_audio_history.append((audio_embeds, bridge))
                    trace("track_b_delegate", query=delegate_query[:160], **meta)
                    if pending_barge_cut:
                        pending_barge_cut = False
                        active_speech_probe_epoch = None
                        await cut_speech()
                    await socket.send_json({
                        "kind": "foreground_result",
                        "text": bridge,
                        "source": "track_b",
                        "floor_action": "delegate",
                        "delegate_query": delegate_query,
                        **meta,
                    })
                    offer_speech(bridge)
                    await start_background(delegate_query, source="track_b_delegate", general=delegate_query)
                    return
                if not spoken:
                    if not await _commit_probe_if_needed("stay_silent"):
                        return
                    if audio_embeds is not None:
                        track_b_audio_history.append((audio_embeds, STAY_SILENT_TOKEN))
                    had_barge = _resume_barge_if_needed()
                    await socket.send_json({"kind": "foreground_silent", "source": "track_b", **meta})
                    if had_barge:
                        await socket.send_json({"kind": "recognition_empty", "source": "track_b"})
                    return
                if not await _commit_probe_if_needed(action):
                    return
                if tail.strip():
                    await _enqueue_clause(tail.strip())
                if audio_embeds is not None:
                    track_b_audio_history.append((audio_embeds, spoken))
                trace("track_b_turn_ready", floor_action=action, committed=committed, **meta)
                await socket.send_json({
                    "kind": "foreground_result",
                    "text": spoken,
                    "source": "track_b",
                    "floor_action": action,
                    **meta,
                })
                if not played:
                    if pending_barge_cut:
                        pending_barge_cut = False
                        active_speech_probe_epoch = None
                        await cut_speech()
                    offer_speech(spoken)
            finally:
                tts_q.put_nowait(None)

        async def recognize(frames, epoch):
            async def read_frames():
                while (frame := await frames.get()) is not None:
                    yield frame

            async with aclosing(read_frames()) as audio:
                if getattr(listener, 'partial_endpoint', None):
                    return await listener.recognize_with_partials(
                        audio, lambda text, input_samples: draft_partial(text, epoch, input_samples))
                if hasattr(listener, "recognize_stream"):
                    return await listener.recognize_stream(audio)
                return await listener.recognize(b"".join([frame async for frame in audio]))

        def recognition_finished(task, epoch):
            if task.cancelled():
                trace('recognizer_finished', capture_epoch=epoch, outcome='cancelled')
            elif (error := task.exception()) is not None:
                trace('recognizer_finished', capture_epoch=epoch, outcome='failed', error=type(error).__name__)
            else:
                outcome = 'transcript' if task.result().strip() else 'empty'
                trace('recognizer_finished', capture_epoch=epoch, outcome=outcome)

        async def release_capture(epoch, reason):
            nonlocal capture, capture_tail
            if epoch == capture_epoch and capture is not None:
                capture = None
                capture_tail = True
                evidence = partial_endpoint.evidence() if partial_endpoint else {}
                trace('mic_end', frames=frame_count, reason=reason, **evidence)
                await socket.send_json({'kind': 'microphone_endpoint', 'capture_epoch': epoch})

        async def apply_turn_tool(name, raw, options, history, latest):
            nonlocal cancel_confirmation
            arguments = scoped_tool_arguments(turn_request('Current turn', **options), name, raw)
            if name in {'cancel_lookup', 'replace_lookup', 'lookup_record'}:
                field, name_in_register = arguments['field'], arguments['project']
                project = resolve_spoken_project(name_in_register, records or ())
                matched_field = resolve_spoken_field(field, records[project]) if project else None
                if not project or matched_field is None:
                    if name == 'lookup_record' and route_spoken(latest)[0] == 'foreground':
                        summary = f'{field} for {name_in_register}'.strip()
                        question = background_task_question(latest, summary, history, latest)
                        await start_background(question, source='foreground_lookup_fallback', general=latest)
                        return None
                    raise ValueError(
                        f'Foreground tool did not resolve a register entry: '
                        f'tool={name} project={name_in_register!r} field={field!r}'
                    )
                matches_pending = pending_record and tuple(map(_record_key, pending_record)) == (
                    _record_key(matched_field), _record_key(project))
                if name == 'cancel_lookup':
                    if not matches_pending:
                        raise ValueError('Cancellation did not identify the pending lookup')
                    if route_spoken(latest)[0] != 'cancel':
                        cancel_confirmation = (live.revision, clock.time() + _CANCEL_CONFIRM_SECONDS)
                        trace('register_cancel_confirmation_requested', revision=live.revision)
                        return 'confirm_cancel'
                    await socket.send_json(cancel_background('foreground_model'))
                elif not matches_pending:
                    await start_background((_record_key(matched_field), project), source='foreground_model')
                elif name == 'replace_lookup':
                    raise ValueError('Replacement did not change the pending lookup')
            elif name == 'cancel_task':
                await socket.send_json(cancel_background('foreground_model'))
            else:
                goal = arguments['goal']
                question = background_task_question(goal, arguments['context_summary'], history, latest)
                await start_background(question, source='foreground_model', general=goal)
            return None

        async def run_shadow_s2(user_text, s1_answer, history, epoch, revision):
            provider_name = live.selected
            provider = providers[provider_name]
            try:
                prompt = shadow_deepen_prompt(user_text, s1_answer, history)
                trace('shadow_s2_started', provider=provider_name)
                if hasattr(provider, 'ask_async'):
                    raw = await provider.ask_async(prompt)
                else:
                    raw = await asyncio.to_thread(lambda: ''.join(provider.ask_stream(prompt)))
                if capture_epoch != epoch or live.revision != revision or capture is not None or live.pending is not None:
                    trace('shadow_s2_discarded', reason='stale_turn')
                    return
                followup = parse_shadow_followup(raw)
                if followup is None:
                    trace('shadow_s2_noop', provider=provider_name)
                    return
                while running(speech):
                    await asyncio.sleep(0.02)
                    if capture_epoch != epoch or live.revision != revision or capture is not None or live.pending is not None:
                        trace('shadow_s2_discarded', reason='stale_during_playback')
                        return
                trace('shadow_s2_delivered', provider=provider_name)
                await socket.send_json({"kind": "shadow_deepen", "text": followup,
                                        "capture_epoch": epoch, "provider": provider_name})
                if not offer_speech(followup):
                    dialogue_history.append(('assistant', followup))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                trace('shadow_s2_failed', provider=provider_name, error=type(error).__name__)

        async def serve_pause(text, pause_ms, epoch, voice_span=None):
            nonlocal cancel_confirmation, ended_at, preceding_frames, turn, handling_control
            nonlocal held_probe, deferred_register_epoch, shadow_task
            revision = live.revision
            history = [dict(role=role, content=content) for role, content in dialogue_history]
            state, pending = 'idle', None
            if live.pending is not None:
                if live.record_task:
                    field, project = pending_record
                    state, pending = 'register_pending', f'{field} of {project}'
                else:
                    state, pending = 'task_pending', pending_goal
            options = dict(pause_ms=pause_ms, history=history, state=state, pending=pending)
            if prosody_tags and partial_endpoint is not None and (tag := partial_endpoint.prosody_tag()):
                options['prosody'] = tag
            if s1_micro_tools:
                options['s1_micro_tools'] = True
            if natural_persona and _accepts_kwarg(foreground.foreground_turn_stream, 'natural_persona'):
                options['natural_persona'] = True
            committed = voice_span is None
            if not committed and pause_ms < MAX_HOLD_MS and _is_cataphoric_setup(text):
                held_probe = (voice_span, text, revision, PROBE_PAUSE_MS)
                trace('cataphoric_setup_hold', pause_ms=pause_ms)
                return
            floor_taken = False
            backchannel = played = False
            fragments, tail = [], ''
            queue = asyncio.Queue()
            joined_captures = None
            explicit_turn = False

            def current():
                return (capture_epoch == epoch and live.revision == revision
                        and (capture is None if committed else partial_endpoint is not None
                             and capture is not None and partial_endpoint.last_voice == voice_span
                             and partial_endpoint.quiet > 0))

            if voice_span is not None and preceding:
                action, _ = route_spoken(text)
                explicit_turn = action != 'foreground' and (action != 'lookup' or records)
                if not explicit_turn:
                    snapshot = tuple(preceding)
                    earlier_results = await asyncio.gather(
                        *(asyncio.shield(task) for task in snapshot), return_exceptions=True)
                    if not current():
                        return
                    previous_texts = [piece for piece in earlier_results if isinstance(piece, str)]
                    text = ' '.join(piece.strip() for piece in (*previous_texts, text) if piece.strip())
                    joined_captures = (len(earlier_results) + 1, len(earlier_results) - len(previous_texts))

            if voice_span is not None and (
                    deferred_register_epoch == epoch or
                    _unresolved_register_name(text, records, record_fields, pending=state == 'register_pending')):
                if not current():
                    return
                if deferred_register_epoch != epoch:
                    deferred_register_epoch = epoch
                    trace('register_name_waits_for_final')
                if pause_ms == MAX_HOLD_MS:
                    capture.put_nowait(None)
                    turn = asyncio.current_task()
                    await release_capture(epoch, 'unresolved_register_name')
                    if capture_epoch == epoch:
                        turn = asyncio.create_task(microphone_turn(recognition, epoch, tuple(preceding)))
                return

            if natural_persona:
                if mute_policy['armed']:
                    if epoch > mute_policy['armed_epoch'] and _matches_wake_cue(text, mute_policy['cue']):
                        old_cue = mute_policy['cue']
                        mute_policy.update(
                            armed=False, cue=None, disarmed_epoch=epoch,
                            disarmed_cue=old_cue, revision=mute_policy['revision'] + 1,
                        )
                        trace('conditional_silence_disarmed', cue=old_cue, capture_epoch=epoch)
                    else:
                        if not committed:
                            return
                        ended_at = None
                        preceding.clear()
                        preceding_frames = 0
                        dialogue_history.append(('user', text))
                        dialogue_history.append(('assistant', '[stayed silent]'))
                        trace('conditional_silence_enforced', cue=mute_policy['cue'], capture_epoch=epoch)
                        await socket.send_json(dict(kind='foreground_silent', capture_epoch=epoch,
                                                    armed=True, cue=mute_policy['cue']))
                        return
                elif not committed and _SILENCE_CMD_RE.search(text) and pause_ms < MAX_HOLD_MS:
                    return
                elif committed and (cue := _extract_silence_cue(text)) is not None:
                    mute_policy.update(
                        armed=True, cue=cue, armed_epoch=epoch,
                        disarmed_epoch=-1, disarmed_cue=None,
                        revision=mute_policy['revision'] + 1,
                    )
                    ended_at = None
                    preceding.clear()
                    preceding_frames = 0
                    retire_readout()
                    cancel_shadow('conditional_silence_armed')
                    await cut_speech()
                    dialogue_history.append(('user', text))
                    dialogue_history.append(('assistant', '[stayed silent]'))
                    trace('conditional_silence_armed', cue=cue, capture_epoch=epoch)
                    await socket.send_json(dict(kind='foreground_silent', capture_epoch=epoch,
                                                armed=True, cue=cue))
                    return
                if not mute_policy['armed']:
                    # Drop suppressed [stayed silent] turn pairs from model prompt history
                    # so post-wake turns cannot deadlock in silent few-shot inertia.
                    cleaned = []
                    i = 0
                    raw_hist = list(dialogue_history)
                    while i < len(raw_hist):
                        role_i, content_i = raw_hist[i]
                        if (role_i == 'user' and i + 1 < len(raw_hist)
                                and raw_hist[i + 1] == ('assistant', '[stayed silent]')):
                            i += 2
                            continue
                        if role_i == 'assistant' and content_i == '[stayed silent]':
                            i += 1
                            continue
                        cleaned.append(dict(role=role_i, content=content_i))
                        i += 1
                    history = cleaned
                    options['history'] = history
                    if (mute_policy.get('disarmed_epoch') == epoch
                            and _accepts_kwarg(foreground.foreground_turn_stream, 'silence_disarmed_cue')):
                        options['silence_disarmed_cue'] = mute_policy['disarmed_cue']

            route, target = route_spoken(text)
            if (voice_span is not None and route == 'foreground'
                    and not _CONFIRM_CANCEL.fullmatch(text) and not _KEEP_LOOKUP.fullmatch(text)
                    and _is_assistant_echo(text, last_assistant_spoken[0], clock.time() - last_assistant_spoken[1])):
                return
            protected_redirect = None
            if state == 'register_pending' and route == 'redirect':
                field, name = target
                project = exact_project(name)
                if (project and sum(_record_key(key) == field for key in records[project]) == 1
                        and (field, _record_key(project)) != tuple(map(_record_key, pending_record))):
                    protected_redirect = field, project

            async def queued_sections():
                while (section := await queue.get()) is not None:
                    yield section

            def enqueue(section):
                nonlocal played
                if section.strip() and current():
                    if not played:
                        played = offer_speech(queued_sections())
                    if played:
                        queue.put_nowait(section.strip())

            async def take_floor():
                nonlocal committed, ended_at, preceding_frames, turn, floor_taken
                if floor_taken:
                    return
                if not committed:
                    capture.put_nowait(None)
                    committed = True
                    turn = asyncio.current_task()
                    if explicit_turn and preceding:
                        stale = tuple(preceding)
                        preceding.clear()
                        preceding_frames = 0
                        ended_at = None
                        for task in stale:
                            task.cancel()
                        await asyncio.gather(*stale, return_exceptions=True)
                    elif preceding:
                        if joined_captures is not None:
                            trace('microphone_joined', captures=joined_captures[0],
                                  ignored_earlier_failures=joined_captures[1])
                        preceding.clear()
                        preceding_frames = 0
                        ended_at = None
                    await release_capture(epoch, 'foreground_turn')
                if current():
                    floor_taken = True
                    ended_at = None
                    preceding.clear()
                    preceding_frames = 0
                    dialogue_history.append(('user', text))
                    await socket.send_json(dict(kind='heard', text=text, capture_epoch=epoch))

            async def commit_redirect(native):
                await take_floor()
                if not current():
                    return
                source = 'foreground_model' if native else 'runtime_spoken_redirect'
                trace('register_redirect_committed', source=source)
                await start_background(protected_redirect, source=source)
                if capture_epoch == epoch:
                    answer = "I’ll check the new entry."
                    if not offer_speech(answer):
                        dialogue_history.append(('assistant', answer))
                    await socket.send_json(dict(kind='foreground_result', text=answer, capture_epoch=epoch))

            if vad_gate is not None and track_a_vad_chunks:
                vad_buf = b"".join(track_a_vad_chunks)
                if not vad_gate.has_speech_bytes(vad_buf, sample_rate_hz=24_000):
                    trace('vad_non_speech_rejected', track='track_a_pause', backend=vad_gate.backend)
                    return

            trace('foreground_pause_probe', pause_ms=pause_ms, state=state, voiced_frame=voice_span)
            try:
                if awaiting_cancel(capture_started_at):
                    if route_spoken(text)[0] == 'foreground' and _CONFIRM_CANCEL.fullmatch(text):
                        await take_floor()
                        if not current():
                            return
                        answer = 'I stopped that lookup.'
                        enqueue(answer)
                        if not played:
                            dialogue_history.append(('assistant', answer))
                        await socket.send_json(cancel_background('foreground_model'))
                        return
                    if route_spoken(text)[0] == 'foreground' and _KEEP_LOOKUP.fullmatch(text):
                        await take_floor()
                        if not current():
                            return
                        trace('register_cancel_confirmation_declined', revision=live.revision)
                        cancel_confirmation = None
                        answer = "I'll keep checking."
                        enqueue(answer)
                        if not played:
                            dialogue_history.append(('assistant', answer))
                        await socket.send_json(dict(kind='foreground_result', text=answer, capture_epoch=epoch))
                        return
                    trace('register_cancel_confirmation_superseded', revision=live.revision)
                    cancel_confirmation = None
                stream_options = dict(options)
                if (committed or pause_ms == MAX_HOLD_MS) and _accepts_kwarg(foreground.foreground_turn_stream, 'forbid_actions'):
                    stream_options['forbid_actions'] = True
                stream = foreground.foreground_turn_stream(text, **stream_options)
                async with aclosing(foreground_events(stream, allow_live_fallbacks=True)) as events:
                    async for kind, value in events:
                        if not current():
                            return
                        if kind == 'wait':
                            trace('foreground_wait', pause_ms=pause_ms)
                            if committed or pause_ms == MAX_HOLD_MS:
                                raise ValueError('Foreground requested wait at the hold limit')
                            if pause_ms < _MID_HOLD_MS:
                                held_probe = pause_span
                            return
                        if kind == 'backchannel':
                            if committed or pause_ms == MAX_HOLD_MS:
                                raise ValueError('Foreground acknowledgement requires an open turn')
                            backchannel = True
                        elif kind == 'text':
                            if protected_redirect is not None:
                                fragments.append(value)
                                continue
                            if not fragments and not backchannel:
                                trace('first_foreground_delta')
                                await take_floor()
                            if not current():
                                return
                            fragments.append(value)
                            if backchannel:
                                if sum(map(len, fragments)) > 48:
                                    raise ValueError('Foreground acknowledgement exceeded its length limit')
                            else:
                                complete, tail = split_complete_sentences(tail + value, stream=True,
                                                                           first_clause=not played)
                                for section in complete:
                                    enqueue(section)
                        elif kind == 'tool':
                            if natural_persona and value[0] == 'stay_silent':
                                name, raw = value
                                arguments = scoped_tool_arguments(turn_request('Current turn', **options), name, raw)
                                if not committed and capture is not None:
                                    handling_control = True
                                    capture.put_nowait(None)
                                    await release_capture(epoch, 'foreground_stay_silent')
                                    preceding.clear()
                                    preceding_frames = 0
                                if played or fragments:
                                    tail = ''
                                    fragments.clear()
                                    retire_readout()
                                    cancel_shadow('foreground_stay_silent')
                                    await cut_speech()
                                if not floor_taken:
                                    dialogue_history.append(('user', text))
                                dialogue_history.append(('assistant', '[stayed silent]'))
                                trace('foreground_stay_silent', reason=arguments['reason'][:120])
                                if committed and not mute_policy['armed'] and mute_policy.get('disarmed_epoch') != epoch:
                                    cue = (_extract_silence_cue(text)
                                           or _extract_cue_from_reason(arguments.get('reason', '')))
                                    if cue is not None:
                                        mute_policy.update(armed=True, cue=cue, armed_epoch=epoch,
                                                           disarmed_epoch=-1, disarmed_cue=None,
                                                           revision=mute_policy['revision'] + 1)
                                        trace('conditional_silence_armed', cue=cue,
                                              source='stay_silent_tool', capture_epoch=epoch)
                                await socket.send_json(dict(kind='foreground_silent', capture_epoch=epoch,
                                                            armed=mute_policy['armed'], cue=mute_policy['cue']))
                                return
                            if s1_micro_tools and value[0] in {CALCULATE, CONGRUENCES}:
                                name, raw = value
                                arguments = scoped_tool_arguments(turn_request('Current turn', **options), name, raw)
                                result_text = tool_answer(name, arguments)
                                await take_floor()
                                if not current():
                                    return
                                enqueue(tail)
                                tail = ''
                                enqueue(result_text)
                                if not played:
                                    dialogue_history.append(('assistant', result_text))
                                trace('foreground_micro_tool', tool=name)
                                await socket.send_json(dict(kind='foreground_result', text=result_text,
                                                            capture_epoch=epoch, micro_tool=name))
                                return
                            if protected_redirect is not None:
                                name, raw = value
                                arguments = scoped_tool_arguments(turn_request('Current turn', **options), name, raw)
                                field, project = protected_redirect
                                native = (name == 'replace_lookup' and _record_key(arguments['field']) == field
                                          and _record_key(arguments['project']) == _record_key(project))
                                await commit_redirect(native)
                                return
                            confirming = value[0] == 'cancel_lookup' and route_spoken(text)[0] != 'cancel'
                            if not confirming:
                                enqueue(tail)
                            tail = ''
                            outcome = await apply_turn_tool(*value, options, history, text)
                            if outcome == 'confirm_cancel':
                                await take_floor()
                                if not current():
                                    return
                                if played:
                                    await cut_speech()
                                prompt = 'Should I cancel the lookup?'
                                if not offer_speech(prompt):
                                    dialogue_history.append(('assistant', prompt))
                                await socket.send_json(dict(kind='foreground_result', text=prompt,
                                                            capture_epoch=epoch))
                                return
                            return
                answer = ''.join(fragments).strip()
                if protected_redirect is not None and (committed or answer and not backchannel):
                    await commit_redirect(False)
                    return
                if not current() or not answer:
                    return
                if backchannel:
                    if offer_speech(answer, continuing=voice_span):
                        trace('foreground_backchannel', pause_ms=pause_ms)
                else:
                    enqueue(tail)
                    if not played:
                        dialogue_history.append(('assistant', answer))
                    await socket.send_json(dict(kind='foreground_result', text=answer, capture_epoch=epoch))
                    if (state == 'idle' and live.pending is None and len(answer.split()) <= 14
                            and _DEFERRAL_BRIDGE.fullmatch(answer)):
                        question = background_task_question(text, text, history, text)
                        await start_background(question, source='foreground_bridge_recovery', general=text)
                    elif shadow_s2 and live.pending is None:
                        emb = locals().get("turn_audio_embedding")
                        if audio_router is not None and emb is not None and not audio_router.should_trigger_shadow_s2(emb):
                            trace('shadow_s2_gated_out', provider=provider_name)
                        else:
                            cancel_shadow('superseded_by_new_turn')
                            shadow_task = asyncio.create_task(run_shadow_s2(text, answer, history, epoch, revision))
            except Exception as error:
                if current():
                    if protected_redirect is not None and committed:
                        await commit_redirect(False)
                        return
                    trace('foreground_failed', stage='turn_decision', error=type(error).__name__,
                          detail=str(error)[:160])
                    if committed:
                        await socket.send_json(dict(kind='foreground_failed', stage='generation',
                                                    error=type(error).__name__))
            finally:
                queue.put_nowait(None)

        def scan_pause():
            nonlocal pause_span, pause_task
            if capture is None or not model_turns:
                return
            probe = partial_endpoint.model_probe()
            if probe:
                span, text, milliseconds = probe
                key = (span, text, live.revision)
                phase = PROBE_PAUSE_MS
                if milliseconds == MAX_HOLD_MS:
                    phase = MAX_HOLD_MS
                elif milliseconds >= _MID_HOLD_MS and held_probe == (*key, PROBE_PAUSE_MS):
                    phase = _MID_HOLD_MS
                identity = (*key, phase)
                if identity != pause_span:
                    if running(pause_task):
                        pause_task.cancel()
                    pause_span = identity
                    pause_task = asyncio.create_task(serve_pause(text, milliseconds, capture_epoch, span))
            elif partial_endpoint.quiet == 0 and running(pause_task):
                pause_task.cancel()
                trace('foreground_pause_superseded', reason='voice_resumed')

        async def microphone_turn(recognized, epoch, previous=()):
            nonlocal cancel_confirmation, pending_barge_cut
            nonlocal draft, ended_at, preceding_frames, record_clarification
            stage = "recognition"
            try:
                if semantic_endpoint:
                    result = await recognized
                    await release_capture(epoch, result['endpoint'])
                    text = result['text'].strip()
                else:
                    # A subsequent capture may continue an uncommitted turn. Cancelling
                    # this consumer must leave its recognizer available to that capture.
                    latest = (await asyncio.shield(recognized)).strip()
                    if epoch != capture_epoch:
                        return
                    action, _ = route_spoken(latest)
                    explicit = action != 'foreground' and (action != 'lookup' or records)
                    text = latest
                    if previous and not explicit:
                        earlier_results = await asyncio.gather(
                            *(asyncio.shield(task) for task in previous), return_exceptions=True)
                        if epoch != capture_epoch:
                            return
                        previous_texts = [piece for piece in earlier_results if isinstance(piece, str)]
                        text = ' '.join(piece.strip() for piece in (*previous_texts, latest) if piece.strip())
                        trace('microphone_joined', captures=len(earlier_results) + 1,
                              ignored_earlier_failures=len(earlier_results) - len(previous_texts))
                    if not model_turns:
                        ended_at = None
                        preceding.clear()
                        preceding_frames = 0
                    if explicit and previous:
                        for task in previous:
                            task.cancel()
                        await asyncio.gather(*previous, return_exceptions=True)
                        preceding.clear()
                        preceding_frames = 0
                if epoch != capture_epoch:
                    return
                if not text:
                    pending_barge_cut = False
                    ended_at = None
                    preceding.clear()
                    preceding_frames = 0
                    discard_draft('recognition_empty')
                    trace('recognition_empty')
                    await socket.send_json({"kind": "recognition_empty"})
                    return
                if (route_spoken(text)[0] == 'foreground'
                        and not _CONFIRM_CANCEL.fullmatch(text) and not _KEEP_LOOKUP.fullmatch(text)
                        and _is_assistant_echo(text, last_assistant_spoken[0], clock.time() - last_assistant_spoken[1])):
                    pending_barge_cut = False
                    ended_at = None
                    preceding.clear()
                    preceding_frames = 0
                    discard_draft('assistant_echo')
                    trace('echo_transcript_ignored')
                    await socket.send_json({"kind": "recognition_empty"})
                    return
                if pending_barge_cut:
                    pending_barge_cut = False
                    await cut_speech()
                stage = "generation"
                trace('recognition_ready')
                if model_turns:
                    await serve_pause(text, MAX_HOLD_MS, epoch)
                    return
                await socket.send_json({"kind": "heard", "text": text, "capture_epoch": epoch})
                if epoch != capture_epoch:
                    return
                history = tuple(dialogue_history)
                dialogue_history.append(('user', text))
                action, target = route_spoken(text)
                if awaiting_cancel(capture_started_at):
                    if action == 'foreground' and _CONFIRM_CANCEL.fullmatch(text):
                        await socket.send_json(cancel_background('microphone'))
                        answer = 'I stopped that lookup.'
                    elif action == 'foreground' and _KEEP_LOOKUP.fullmatch(text):
                        trace('register_cancel_confirmation_declined', revision=live.revision)
                        cancel_confirmation = None
                        answer = "I'll keep checking."
                    else:
                        trace('register_cancel_confirmation_superseded', revision=live.revision)
                        cancel_confirmation = None
                        answer = None
                    if answer is not None:
                        discard_draft('confirmed_control')
                        await socket.send_json({"kind": "foreground_result", "text": answer})
                        offer_speech(answer)
                        return
                if action != 'foreground':
                    discard_draft('spoken_control')
                if action == 'cancel':
                    await socket.send_json(cancel_background('microphone'))
                    if not target:
                        return
                    text = target
                    action, target = route_spoken(text, pending=False)
                use_runtime_lookup = action == 'lookup' and bool(records)
                if use_runtime_lookup and model_register and isinstance(target, str):
                    request = _record_request(target, record_fields)
                    use_runtime_lookup = request is not None and (not request[0] or exact_project(request[1]) is None)
                if action == 'delegate' or action == 'redirect' or use_runtime_lookup:
                    if action == 'redirect':
                        trace('register_spoken_redirect')
                    await start_background(target, source='microphone')
                    return
                record_clarification = None
                trace('foreground_requested')
                if model_register:
                    await model_register_turn(text, history, epoch, action == 'lookup')
                    return
                if not hasattr(foreground, "foreground_stream"):
                    prompt = foreground_prompt(text)
                    answer = await asyncio.to_thread(lambda: "".join(foreground.ask_stream(prompt)))
                    if answer.strip():
                        trace('foreground_text_ready')
                        await socket.send_json({"kind": "foreground_result", "text": answer})
                        offer_speech(answer)
                    return

                queue = asyncio.Queue()  # Upper bound is the server's token cap per turn.

                async def waiting_sections():
                    while (piece := await queue.get()) is not None:
                        yield piece

                fragments = []
                tail = ""
                speech_sections_started = False
                buffered = None
                prepared = None
                if draft is not None and draft.matches(epoch, text, history):
                    draft.claimed = True
                    buffered = draft.parts
                    prepared, draft.audio = draft.audio, None
                    trace('foreground_draft_committed', already_buffered=buffered.qsize())
                else:
                    discard_draft('final_mismatch')
                try:
                    async with aclosing(foreground_deltas(text, history, buffered)) as deltas:
                        async for delta in deltas:
                            if not fragments:
                                trace('first_foreground_delta')
                            fragments.append(delta)
                            ready, tail = split_complete_sentences(tail + delta)
                            for piece in ready:
                                if speech_enabled and not speech_sections_started:
                                    speech_sections_started = offer_speech(waiting_sections(), prepared=prepared)
                                    if speech_sections_started:
                                        prepared = None
                                if speech_enabled:
                                    queue.put_nowait(piece)
                    answer = "".join(fragments).strip()
                    if not answer:
                        raise ValueError("No foreground text returned")
                    trace('foreground_text_ready')
                    await socket.send_json({"kind": "foreground_result", "text": answer})
                    if speech_sections_started and tail.strip():
                        queue.put_nowait(tail.strip())
                    elif not speech_sections_started:
                        if offer_speech(answer, prepared=prepared):
                            prepared = None
                finally:
                    if draft is not None and draft.identity[0] == epoch:
                        draft.cancel()
                        draft = None
                    if prepared is not None:
                        await prepared.close()
                    queue.put_nowait(None)
            except Exception as error:
                if epoch != capture_epoch:
                    return
                discard_draft('turn_failed')
                if semantic_endpoint:
                    await release_capture(epoch, 'listener_error')
                else:
                    ended_at = None
                    for task in preceding:
                        task.cancel()
                    await asyncio.gather(*preceding, return_exceptions=True)
                    if epoch != capture_epoch:
                        return
                    preceding.clear()
                    preceding_frames = 0
                trace('foreground_failed', stage=stage, error=type(error).__name__)
                await socket.send_json({"kind": "foreground_failed", "stage": stage,
                                        "error": type(error).__name__})

        async def read_background(result):
            if result.receipt is not None:
                field, project, value = (result.receipt[key] for key in ('field', 'project', 'value'))
                receipt = dict(task=f'{field} of {project}', status='verified', value=value)
                allowed = (result.text, f'For {project}, the {field} is {value}.')
            elif result.error:
                if natural_persona:
                    trace('foreground_receipt_readout', revision=result.revision, status='unavailable', direct=True)
                    return "I wasn't able to get a clear answer for that just now."
                task = f'{pending_record[0]} of {pending_record[1]}' if live.record_task and pending_record else pending_goal
                receipt = dict(task=(task or 'Background request')[:1600], status='unavailable', value='')
                allowed = ("I couldn't get that result.", 'That result is unavailable.')
            else:
                if natural_persona:
                    trace('foreground_receipt_readout', revision=result.revision, status='provider_result', direct=True)
                    return result.text
                receipt = dict(task=(pending_goal or 'Background request')[:1600], status='provider_result',
                               value=result.text)
                allowed = (f'The background model reports: {result.text}',
                           f'Here is what the background model found: {result.text}')
            history = [dict(role=role, content=content) for role, content in dialogue_history]
            parts = []
            try:
                text = receipt_text(receipt)
                stream = foreground.foreground_turn_stream(text, pause_ms=PROBE_PAUSE_MS, history=history, state='receipt')
                async with asyncio.timeout(1.25), aclosing(foreground_events(stream)) as events:
                    async for kind, part in events:
                        if kind != 'text':
                            raise ValueError('A readout can only contain speech')
                        parts.append(part)
                        if sum(map(len, parts)) > max(map(len, allowed)):
                            raise ValueError('Readout added content beyond the receipt')
                candidate = ''.join(parts).strip()
                if candidate in allowed:
                    trace('foreground_receipt_readout', revision=result.revision, status=receipt['status'])
                    return candidate
            except (ClientError, TimeoutError, ValueError, OSError, KeyError, TypeError, RuntimeError):
                pass
            trace('foreground_receipt_fallback', revision=result.revision, status=receipt['status'])
            return allowed[0]

        async def deliver():
            nonlocal readout_task
            while not socket.closed:
                if mute_policy['armed'] or handling_control or capture is not None or running(turn) or running(speech) or awaiting_cancel():
                    await asyncio.sleep(.02)
                    continue
                background_event.clear()
                result = live.peek() if model_turns else live.poll()
                if result is None:
                    try:
                        await asyncio.wait_for(background_event.wait(), timeout=.02)
                    except TimeoutError:
                        pass
                    continue
                epoch = capture_epoch
                text = result.text
                if model_turns:
                    readout_task = asyncio.create_task(read_background(result))
                    try:
                        text = await readout_task
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                        continue
                    finally:
                        readout_task = None
                    if handling_control or not current_speech(epoch, result.revision) or not live.is_current(result):
                        continue
                    if live.poll() is not result:
                        continue
                await socket.send_json({"kind": "background_result", **asdict(result), "text": text,
                                        **({'capture_epoch': epoch} if model_turns else {})})
                trace('background_result', revision=result.revision, provider=result.provider,
                      verified_record=result.receipt is not None, failed=result.error is not None)
                if text and (model_turns or not result.error) and live.is_current(result) and current_speech(epoch, result.revision):
                    if not offer_speech(text, result.revision) and model_turns:
                        dialogue_history.append(('assistant', text))

        async def ingest_pcm(pcm):
            nonlocal capture, ended_at, frame_count, handling_control, retry_after_resume, drafted_epoch, turn
            if len(pcm) != 1920 * 4 or frame_count >= 150:
                capture = None
                recognition.cancel()
                raise ValueError()
            if vad_gate is not None:
                track_a_vad_chunks.append(pcm)
            decision = observe_endpoint(pcm) if observe_endpoint else None
            reason = partial_endpoint.observe(pcm) if partial_endpoint else None
            capture.put_nowait(pcm)
            frame_count += 1
            if model_turns:
                if partial_endpoint.quiet == 0 and running(speech) and not pending_barge_cut:
                    await cut_speech()
                scan_pause()
                if partial_endpoint.quiet * 80 >= MAX_HOLD_MS and partial_endpoint.model_probe() is None:
                    if running(pause_task):
                        pause_task.cancel()
                    reason = 'foreground_hold_limit'
                elif (natural_persona and reason is None and partial_endpoint.quiet * 80 >= SPEECH_EAGERNESS_PRESETS[session_eagerness][1]):
                    stripped = partial_endpoint.text.strip()
                    last_word = stripped.rstrip('.?!,;:').rsplit(None, 1)[-1].lower() if stripped else ''
                    if not _is_cataphoric_setup(stripped) and stripped.endswith(('.', '?', '!')) and last_word not in _OPEN_TURN_WORDS:
                        if running(pause_task):
                            pause_task.cancel()
                        reason = 'foreground_natural_release'
            if prevoice and partial_endpoint and drafted_epoch != capture_epoch and partial_endpoint.can_prepare():
                draft_partial(partial_endpoint.text, capture_epoch, partial_endpoint.input_samples)
            if (draft is not None and draft.unpunctuated and partial_endpoint is not None
                    and partial_endpoint.quiet == 0):
                discard_draft('voice_resumed')
                if retry_after_resume:
                    drafted_epoch = None
                    retry_after_resume = False
            if decision is not None:
                trace('acoustic_endpoint_candidate', frames=frame_count, **decision)
                if decision['release']:
                    reason = 'ami_acoustic'
            if reason is not None:
                # Capture clears before endpoint acknowledgement, but delivery
                # must wait until its final transcript has a turn consumer.
                handling_control = True
                capture.put_nowait(None)
                ended_at = None if model_turns else clock.time()
                await release_capture(capture_epoch, reason)
                turn = asyncio.create_task(microphone_turn(recognition, capture_epoch, tuple(preceding)))

        delivery = asyncio.create_task(deliver())
        sockets.add(socket)
        inputs = room_inputs(socket, rtc_frames)
        try:
            async for message, from_rtc in inputs:
                try:
                    if message.type == WSMsgType.BINARY:
                        if from_rtc:
                            if message.extra != rtc_generation or rtc_peer is None:
                                continue
                            if capture is None:
                                rtc_preroll.append((clock.time(), message.data))
                                continue
                        elif webrtc_microphone:
                            raise ValueError('This room receives microphone audio over WebRTC')
                        if capture_tail and len(message.data) == 7680:
                            continue
                        if capture is not None and (listener or active_track == "track_b"):
                            if active_track == "track_b":
                                track_b_pcm_chunks.append(message.data)
                                frame_count += 1
                                # Retire playback as soon as an interruption is voiced.
                                # Keep collecting the complete turn for the native engine.
                                if (pending_barge_cut and vad_gate is not None
                                        and frame_count >= 3 and frame_count % 2 == 1
                                        and vad_gate.has_speech_bytes(b"".join(track_b_pcm_chunks),
                                                                      sample_rate_hz=24_000)):
                                    trace("track_b_vad_barge_confirmed", frames=frame_count)
                                    await cut_speech()
                                if _pcm_frame_voiced(message.data):
                                    track_b_voiced_frames += 1
                                    track_b_quiet_frames = 0
                                    if running(track_b_pause_task):
                                        track_b_pause_task.cancel()
                                        trace('track_b_probe_superseded', reason='voice_resumed')
                                else:
                                    track_b_quiet_frames += 1
                                    if (track_b_voiced_frames >= 2 and track_b_quiet_frames in (4, SPEECH_EAGERNESS_PRESETS[session_eagerness][0])
                                            and track_b_probed_at_voiced != track_b_voiced_frames
                                            and not running(track_b_pause_task)
                                            and track_b_probe_committed_epoch != capture_epoch):
                                        track_b_probed_at_voiced = track_b_voiced_frames
                                        track_b_pause_task = asyncio.create_task(
                                            run_track_b_turn(list(track_b_pcm_chunks), capture_epoch, committed=False)
                                        )
                                continue
                            await ingest_pcm(message.data)
                            continue
                    if message.type != WSMsgType.TEXT:
                        raise ValueError()
                    handling_control = True
                    control = message.json()
                    if not isinstance(control, dict):
                        raise ValueError()
                    if control.get("kind") == "set_eagerness":
                        value = control.get("eagerness")
                        if not isinstance(value, str) or value not in SPEECH_EAGERNESS_PRESETS:
                            raise ValueError("Invalid speech eagerness")
                        session_eagerness = value
                        trace("speech_eagerness_changed", eagerness=value)
                        await socket.send_json({"kind": "eagerness_selected", "eagerness": value})
                        continue
                    if control == {'kind': 'rtc_ice'} and turn_relay is not None:
                        if rtc_peer is not None:
                            raise ValueError('Close the existing WebRTC microphone first')
                        ice, rtc_config, rtc_expires = turn_relay.ice_config()
                        await socket.send_json({'kind': 'rtc_ice', 'iceServers': [ice],
                                                'iceTransportPolicy': 'relay' if turn_relay.relay_only else 'all'})
                        continue
                    if control.get('kind') == 'rtc_offer' and webrtc_microphone:
                        if (set(control) != {'kind', 'sdp'} or not isinstance(control.get('sdp'), str)
                                or rtc_peer is not None):
                            raise ValueError('Expected one WebRTC microphone offer')
                        if turn_relay is not None:
                            from time import time

                            if rtc_config is None or rtc_expires <= time():
                                await socket.send_json({'kind': 'rtc_failed'})
                                continue
                            candidate_types = re.findall(r'^a=candidate:[^\r\n]*\btyp ([a-z]+)', control['sdp'], re.M)
                            if turn_relay.relay_only and (not candidate_types or set(candidate_types) != {'relay'}):
                                await socket.send_json({'kind': 'rtc_failed'})
                                continue
                        rtc_generation += 1
                        generation = rtc_generation
                        async def receive_rtc(pcm, covered):
                            if covered == 1920 and not socket.closed:
                                await socket.send_json({'kind': 'rtc_media_ready'})
                                trace('rtc_microphone_first_frame')
                            if rtc_frames.full():
                                rtc_frames.get_nowait()
                                trace('rtc_media_dropped')
                            rtc_frames.put_nowait((generation, pcm))

                        rtc_peer = RoomOpusPeer(receive_rtc, configuration=rtc_config, receive_only=True,
                                               replies=webrtc_replies)
                        rtc_config = None
                        try:
                            async with asyncio.timeout(6):
                                answer = await rtc_peer.answer(control['sdp'])
                            await socket.send_json({'kind': 'rtc_answer', 'sdp': answer})
                            trace('rtc_microphone_negotiated', relay_only=bool(turn_relay and turn_relay.relay_only),
                                  opus_replies=webrtc_replies)
                        except Exception:
                            await rtc_peer.close()
                            rtc_peer = None
                            await socket.send_json({'kind': 'rtc_failed'})
                        continue
                    if control == {'kind': 'rtc_close'} and webrtc_microphone:
                        if rtc_peer is not None:
                            # Retire the sender before closing the transport it owns.
                            if webrtc_replies and running(speech):
                                await cut_speech()
                            await rtc_peer.close()
                            rtc_peer = None
                        rtc_preroll.clear()
                        continue
                    if control.get('kind') == 'playback_underrun':
                        if (set(control) != {'kind', 'speech_id', 'sequence', 'browser_ms'}
                                or type(control['speech_id']) is not int or not 0 < control['speech_id'] <= speech_id
                                or type(control['sequence']) is not int or not 0 <= control['sequence'] < sequence
                                or type(control['browser_ms']) not in (int, float)
                                or not 0 <= control['browser_ms'] <= 1e9):
                            raise ValueError('Invalid playout underrun receipt')
                        trace('playback_underrun', speech_id=control['speech_id'], sequence=control['sequence'],
                              browser_ms=control['browser_ms'])
                        continue
                    if control.get('kind') == 'playback_drained':
                        if (set(control) != {'kind', 'speech_id'}
                                or type(control['speech_id']) is not int
                                or not 0 < control['speech_id'] <= speech_id):
                            raise ValueError('Invalid playback drained receipt')
                        if control['speech_id'] == client_playing_speech_id:
                            client_playing_speech_id = 0
                        trace('playback_drained', speech_id=control['speech_id'])
                        continue
                    if control.get('kind') == 'playback_cutoff':
                        expected = {'kind', 'speech_id', 'played_ms', 'played_text_offset', 'browser_ms', 'browser_epoch'}
                        if (set(control) != expected
                                or type(control['speech_id']) is not int or not 0 < control['speech_id'] <= speech_id
                                or type(control['browser_epoch']) is not int
                                or not 0 <= control['browser_epoch'] <= capture_epoch + 1
                                or any(type(control[key]) not in (int, float) or not 0 <= control[key] <= 1e9
                                       for key in ('played_ms', 'browser_ms'))
                                or (control['played_text_offset'] is not None and
                                    (type(control['played_text_offset']) is not int
                                     or not 0 <= control['played_text_offset'] <= 4000))):
                            raise ValueError('Invalid cutoff receipt')
                        trace('playback_cutoff', **{key: control[key] for key in expected - {'kind'}})
                        if control['speech_id'] == client_playing_speech_id:
                            client_playing_speech_id = 0
                        if control['browser_epoch'] >= capture_epoch:
                            boundaries = aligned_speech.pop(control['speech_id'], {})
                            started_section = speech_started_text.pop(control['speech_id'], None)
                            offset = control['played_text_offset']
                            played_samples = round(control['played_ms'] * 24)
                            if offset in boundaries and boundaries[offset][0] <= played_samples:
                                prefix = ' '.join(section for end, (_, section) in boundaries.items() if end <= offset)
                                dialogue_history.append(('assistant', prefix))
                                trace('assistant_context_updated', speech_id=control['speech_id'], offset=offset)
                            elif offset is None and control['played_ms'] > 0 and started_section and dialogue_history and dialogue_history[-1][0] == 'user':
                                dialogue_history.append(('assistant', ' '.join(started_section.split()[:6]) + '...'))
                        continue
                    if set(control) == {"kind", "question"} and control["kind"] == "delegate":
                        if running(speech):
                            await cut_speech()
                        await start_background(control["question"], source='control')
                        continue
                    if set(control) == {"kind"} and control["kind"] == "unmute_silence":
                        old_cue = mute_policy['cue']
                        mute_policy.update(armed=False, cue=None, revision=mute_policy['revision'] + 1)
                        trace('conditional_silence_unmuted', cue=old_cue, source='manual')
                        await socket.send_json({"kind": "silence_unmuted"})
                        continue
                    if control.get("kind") == "mic_start" and (listener or active_track == "track_b"):
                        if webrtc_microphone and (rtc_peer is None or rtc_peer.peer.connectionState != 'connected'):
                            raise ValueError('Start the WebRTC microphone before opening a capture')
                        fields = {"kind", "capture_epoch"}
                        timed = {"worklet_sample", "browser_ms"}
                        barge_flag = {"barge_probe"} if natural_persona else set()
                        if control != {"kind": "mic_start"} and (
                                not (fields <= set(control) <= (fields | timed | barge_flag))
                                or (timed & set(control)) not in (set(), timed)
                                or ('barge_probe' in control and type(control['barge_probe']) is not bool)
                                or type(control["capture_epoch"]) is not int
                                or control["capture_epoch"] != capture_epoch + 1):
                            raise ValueError("Invalid microphone capture epoch")
                        barge_probe = bool(control.get('barge_probe')) if natural_persona else False
                        onset = {}
                        if 'worklet_sample' in control:
                            sample, browser = control['worklet_sample'], control['browser_ms']
                            if (type(sample) is not int or not 0 < sample < 2**53
                                    or type(browser) not in (int, float) or not 0 <= browser <= 1e9):
                                raise ValueError('Invalid local microphone onset receipt')
                            onset = dict(worklet_sample=sample, browser_ms=browser)
                        capture_epoch += 1
                        speech_active_for_barge = running(speech) or (
                            natural_persona and speech_id > 0 and client_playing_speech_id == speech_id
                        )
                        if not (barge_probe and speech_active_for_barge):
                            retire_readout()
                        cancel_shadow('mic_start')
                        capture_started_at = clock.time()
                        if running(pause_task):
                            pause_task.cancel()
                        pause_task = pause_span = held_probe = None
                        if running(track_b_pause_task):
                            track_b_pause_task.cancel()
                        track_b_pause_task = None
                        track_b_voiced_frames = track_b_quiet_frames = track_b_probed_at_voiced = 0
                        track_b_probe_committed_epoch = -1
                        discard_draft('new_capture')
                        retry_after_resume = True
                        if running(turn):
                            if getattr(listener, 'partial_endpoint', None):
                                trace('recognition_turn_superseded', capture_epoch=capture_epoch - 1)
                            turn.cancel()
                        fits = preceding_frames + frame_count <= _RESUME_FRAMES
                        if (recognition is not None and not semantic_endpoint and ended_at is not None
                                and (running(recognition)
                                     or (fits and clock.time() - ended_at <= _RESUME_WINDOW_S))):
                            retired_recognizers = ()
                            if not fits:
                                # Keep the most recent pending turn when older audio fills the budget.
                                retired_recognizers = tuple(preceding)
                                preceding.clear()
                                preceding_frames = 0
                            preceding.append(recognition)
                            preceding_frames += frame_count
                        else:
                            retired_recognizers = tuple(task for task in (*preceding, recognition) if task is not None)
                            preceding.clear()
                            preceding_frames = 0
                        ended_at = None
                        capture = asyncio.Queue()
                        track_b_pcm_chunks.clear()
                        track_a_vad_chunks.clear()
                        observe_endpoint = acoustic_endpoint.capture() if (acoustic_endpoint is not None and active_track != "track_b") else None
                        partial_endpoint = (PartialTurnEndpoint(model_driven=model_turns, track_prosody=prosody_tags)
                                            if (partial_release or model_turns) and active_track != "track_b" else None)
                        capture_tail = False
                        frame_count = 0
                        trace('mic_start', **onset)
                        for task in retired_recognizers:
                            task.cancel()
                        if active_track == "track_b":
                            recognition = None
                        else:
                            recognition = asyncio.create_task(recognize(capture, capture_epoch))
                            if getattr(listener, 'partial_endpoint', None):
                                recognition.add_done_callback(lambda task, epoch=capture_epoch: recognition_finished(task, epoch))
                        if barge_probe and speech_active_for_barge:
                            pending_barge_cut = True
                            active_speech_probe_epoch = speech_epoch
                        else:
                            pending_barge_cut = False
                            active_speech_probe_epoch = None
                            await cut_speech()
                        await asyncio.gather(*retired_recognizers, return_exceptions=True)
                        if webrtc_microphone:
                            cutoff = clock.time() - .45
                            for arrived, frame in rtc_preroll:
                                if arrived >= cutoff:
                                    await ingest_pcm(frame)
                            rtc_preroll.clear()
                        reply = {"kind": "microphone_listening"}
                        if semantic_endpoint:
                            turn = asyncio.create_task(microphone_turn(recognition, capture_epoch))
                    elif control.get("kind") == "mic_end" and (capture is not None or capture_tail):
                        endpoint_fields = {"kind", "capture_epoch"}
                        signal_fields = {"voiced_ms", "peak_rms_milli", "gain_control"}
                        signal = {}
                        if control != {"kind": "mic_end"} and (
                                set(control) not in (endpoint_fields, endpoint_fields | signal_fields)
                                or type(control["capture_epoch"]) is not int
                                or control["capture_epoch"] != capture_epoch):
                            raise ValueError("Invalid microphone capture epoch")
                        if signal_fields <= control.keys():
                            voice, peak, gain = (control[key] for key in ('voiced_ms', 'peak_rms_milli', 'gain_control'))
                            if (type(voice) is not int or not 0 <= voice <= 80 * frame_count
                                    or type(peak) is not int or not 0 <= peak <= 1000
                                    or (gain is not None and type(gain) is not bool)):
                                raise ValueError("Invalid microphone signal summary")
                            signal = dict(voiced_ms=voice, peak_rms_milli=peak, gain_control=gain)
                        if capture_tail:
                            capture_tail = False
                            continue
                        if running(pause_task):
                            pause_task.cancel()
                        capture.put_nowait(None)
                        capture = None
                        evidence = partial_endpoint.evidence() if partial_endpoint else {}
                        trace('mic_end', frames=frame_count, **signal, **evidence)
                        if active_track == "track_b":
                            if track_b_probe_committed_epoch == capture_epoch:
                                track_b_pcm_chunks.clear()
                                continue
                            if running(track_b_pause_task):
                                track_b_pause_task.cancel()
                            track_b_pause_task = None
                            ended_at = clock.time()
                            buffered = list(track_b_pcm_chunks)
                            track_b_pcm_chunks.clear()
                            turn = asyncio.create_task(run_track_b_turn(buffered, capture_epoch, committed=True))
                        elif not semantic_endpoint:
                            if vad_gate is not None and track_a_vad_chunks:
                                vad_buf = b"".join(track_a_vad_chunks)
                                track_a_vad_chunks.clear()
                                if not vad_gate.has_speech_bytes(vad_buf, sample_rate_hz=24_000):
                                    trace("vad_non_speech_rejected", track="track_a", backend=vad_gate.backend)
                                    pending_barge_cut = False
                                    if running(recognition):
                                        recognition.cancel()
                                    await socket.send_json({"kind": "microphone_recognizing"})
                                    await socket.send_json({"kind": "recognition_empty"})
                                    continue
                            track_a_vad_chunks.clear()
                            ended_at = clock.time()
                            turn = asyncio.create_task(microphone_turn(recognition, capture_epoch, tuple(preceding)))
                        reply = {"kind": "microphone_recognizing"}
                    elif control == {"kind": "enable_readout"} and (speaker or voice_bank is not None or track_b_speaker is not None):
                        speech_enabled = True
                        reply = {"kind": "readout_enabled"}
                    elif control.get("kind") == "select_track" and track_b_engine is not None:
                        if set(control) != {"kind", "track"} or control["track"] not in ("track_a", "track_b"):
                            raise ValueError("Invalid track selection request")
                        active_track = control["track"]
                        ended_at = None
                        for task in preceding:
                            if task is not None:
                                task.cancel()
                        preceding.clear()
                        preceding_frames = 0
                        trace('track_selected', track=active_track)
                        reply = {"kind": "track_selected", "track": active_track}
                    elif control.get("kind") == "select_voice" and voice_bank is not None:
                        if set(control) != {"kind", "voice"}:
                            raise ValueError("Invalid voice selection request")
                        selected_speaker = voice_bank.speaker_for(control["voice"])
                        active_voice = control["voice"]
                        active_speaker = selected_speaker
                        trace('voice_selected', voice=active_voice)
                        reply = {"kind": "voice_selected", "voice": active_voice}
                    elif control == {"kind": "cancel_background_task"}:
                        reply = cancel_background('control')
                        if running(speech):
                            await cut_speech()
                    else:
                        reply = live.control(control)
                        trace('background_model_selected', provider=reply['provider'])
                except (ValueError, TypeError):
                    reply = {"kind": "invalid_control"}
                finally:
                    handling_control = False
                await socket.send_json(reply)
        finally:
            sockets.discard(socket)
            discard_draft('session_closed')
            pending = live.pending
            live.cancel()
            tasks = {task for task in (delivery, speech, turn, pause_task, track_b_pause_task, shadow_task, recognition, pending, *preceding)
                     if task is not None}
            for task in tasks:
                task.cancel()
            try:
                await inputs.aclose()
            finally:
                try:
                    if rtc_peer is not None:
                        await rtc_peer.close()
                    await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    trace('session_closed')
        return socket

    app = web.Application()

    async def shutdown(_):
        await asyncio.gather(*(socket.close(code=WSCloseCode.GOING_AWAY)
                               for socket in tuple(sockets)), return_exceptions=True)

    async def healthz(_):
        return web.json_response({"status": "ok", "active_rooms": len(sockets)})

    app.on_shutdown.append(shutdown)
    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_get("/healthz", healthz)
    root = Path(__file__).resolve().parents[1]
    async def asset(request):
        paths = {
            "playout.mjs": Path(__file__).with_name("playout.mjs"),
            "opus_replies.mjs": Path(__file__).with_name("opus_replies.mjs"),
            "playout.js": root / "serving/hybrid/playout.js",
            "worklet.js": root / "serving/hybrid/worklet.js",
        }
        path = paths.get(request.match_info["name"])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Type": "text/javascript"})

    app.router.add_get("/assets/{name}", asset)
    app.router.add_get("/serving/hybrid/{name}", asset)
    return app


async def run(job, port, credentials, out, speaker_job=None, reference=None,
              reference_identity=None, microphone=False, records=None, semantic_listener=False, *,
              lookup_delay=0, foreground_job=None, acoustic_endpoint=None, asr_partials=False, prevoice=False,
              partial_release=False, model_register=False, trial_identity=None, astra_keychain_service=None,
              room_minutes=DEFAULT_ROOM_MINUTES, room_expiry=None, tts_cached_voice=False, model_turns=False,
              tts_speaker_embedding=False, gemini_keychain_service=None, gemini_api_key_env=None,
              gemini_max_requests=8, local_services=False, allowed_origins=(), daemon=False,
              asr_replica_ports=(), local_foreground_ready=None, webrtc_microphone=False,
              turn_url=None, turn_relay_only=False, webrtc_replies=False,
              prosody_tags=False, s1_micro_tools=False, shadow_s2=False, voice_bank_manifest=None,
              natural_persona=False, track_b_engine=None, track_b_speaker=None,
              neural_vad=None, silero_vad_onnx=None, skip_local_s2=False, audio_router_head=None, speech_eagerness="medium",
              s2_model_label="Qwen3.6-35B-A3B", s2_served_model="duplex-v2-qwen",
              s2_reasoning_effort=None, s2_reasoning_budget=None):
    import secrets
    import signal
    import threading
    import time
    from tempfile import mkdtemp

    from duplex_v2.providers import AstraProxy, GeminiWorker, LocalVLLM, LOCAL_WORKER_REASONING_TOKENS
    from duplex_v2.qwen_live_probe import keychain_key

    if daemon:
        if not local_services or room_expiry is not None:
            raise ValueError('Daemon serving requires local backends without a timed room lease')
    else:
        room_seconds(room_minutes, room_expiry)
    if (turn_url and not webrtc_microphone) or (turn_relay_only and not turn_url):
        raise ValueError('Relay configuration requires a TURN URL and a WebRTC microphone')
    turn_relay = None
    if turn_url:
        from duplex_v2.rtc_media import TurnRelay

        turn_relay = TurnRelay(turn_url, os.environ.get('DUPLEX_TURN_SECRET', ''), turn_relay_only)
    if local_foreground_ready is not None and (not local_services or not model_turns or not reference_identity
            or not foreground_job or not microphone or trial_identity is not None):
        raise ValueError('Restore-bound readiness requires a local streamed voice room')
    if asr_replica_ports and (not local_services or not microphone or semantic_listener
            or len(set(asr_replica_ports)) != len(asr_replica_ports)
            or any(type(replica_port) is not int or not 1 <= replica_port <= 65535
                   or replica_port in {port, 18126, 18127, 18128, 18131} for replica_port in asr_replica_ports)):
        raise ValueError('Additional ASR ports must be distinct, local Nemotron ports outside the primary service ports')
    if gemini_keychain_service is not None and gemini_api_key_env is not None:
        raise ValueError("Select at most one Gemini credential source")
    key = gemini_key = None
    if astra_keychain_service is not None:
        if credentials is not None:
            raise ValueError("Select one Astra credential source")
        key = keychain_key(astra_keychain_service)
        if not key:
            raise RuntimeError("The Astra Keychain item is unavailable")
    elif credentials is not None:
        from evals.native_control_teacher import local_key

        key = local_key(credentials)
    if gemini_keychain_service is not None:
        gemini_key = keychain_key(gemini_keychain_service)
        if not gemini_key:
            raise RuntimeError("The Gemini Keychain item is unavailable")
    elif gemini_api_key_env is not None:
        if not re.fullmatch(r'[A-Z_][A-Z0-9_]*', gemini_api_key_env):
            raise ValueError("Invalid Gemini credential environment variable name")
        gemini_key = os.environ.get(gemini_api_key_env, '').strip()
        if not gemini_key:
            raise RuntimeError(f"The Gemini environment variable {gemini_api_key_env} is unavailable")
    if not (key or gemini_key):
        raise ValueError('Select at least one cloud background credential')
    if skip_local_s2 and not (key or gemini_key):
        raise ValueError('Skipping local S2 requires a cloud background credential')
    if daemon and key:
        raise ValueError('The Astra proxy requires a timed room. Use Gemini for daemon serving.')

    out.mkdir(mode=0o700, exist_ok=daemon)
    if daemon:
        out = Path(mkdtemp(prefix='run-', dir=out))
    scope = secrets.token_hex(16)
    async with AsyncExitStack() as stack:
        health_urls = []
        foreground_models = None
        foreground_name = 'duplex-v2-foreground'
        http = await stack.enter_async_context(ClientSession(timeout=ClientTimeout(total=8)))

        async def check_health(url):
            async with http.get(url, allow_redirects=False) as response:
                response.raise_for_status()

        async def check_foreground_model():
            async with http.get(foreground_models, allow_redirects=False) as response:
                response.raise_for_status()
                rows = (await response.json())['data']
            if not any(row.get('id') == foreground_name for row in rows):
                raise ValueError('The local foreground does not serve the restored startup identity')

        async def service_port(service_job, remote_port):
            if local_services:
                local_port = remote_port
            else:
                relay = await stack.enter_async_context(await start_relay(service_job, remote_port))
                local_port = relay.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{local_port}/health"
            await check_health(url)
            health_urls.append(url)
            return local_port

        relay_port = None if skip_local_s2 else await service_port(job, 18126)
        speaker = listener = voice_bank = None
        listener_replicas = []
        foreground = None
        if foreground_job:
            foreground_port = await service_port(foreground_job, 18131)
            if local_foreground_ready is not None:
                from duplex_v2.room_services import local_room_identity

                service = json.loads(local_foreground_ready.read_bytes())
                foreground_name = service['served_model']
                foreground_models = f'http://127.0.0.1:{foreground_port}/v1/models'
                await check_foreground_model()
            foreground = LocalVLLM(foreground_name, f"http://127.0.0.1:{foreground_port}/v1/chat/completions",
                                   session=http)
        if speaker_job is not None:
            from duplex_v2.speech import QwenSpeaker

            speech_port = await service_port(speaker_job, 18127)
            speech_pool = await stack.enter_async_context(ClientSession(timeout=ClientTimeout(total=75)))
            endpoint = f"http://127.0.0.1:{speech_port}/v1/audio/speech"
            if voice_bank_manifest is not None:
                from duplex_v2.voice_bank import VoiceBank

                bank = VoiceBank.from_manifest(voice_bank_manifest)
                voice_bank = await bank.materialize(endpoint, session=speech_pool, cached=tts_cached_voice)
                speaker = voice_bank.speaker_for(voice_bank.default_voice)
                (out / 'speech-conditioning.json').write_text(json.dumps(dict(
                    mode='voice_bank', cached=tts_cached_voice, default_voice=voice_bank.default_voice,
                    voices=voice_bank.metadata()), indent=2) + '\n')
            else:
                options = dict(session=speech_pool, speaker_embedding=tts_speaker_embedding)
                if tts_cached_voice:
                    speaker = await QwenSpeaker.cached(endpoint, reference, reference_identity, **options)
                else:
                    speaker = QwenSpeaker(endpoint, reference, reference_identity, **options)
                (out / 'speech-conditioning.json').write_text(json.dumps(dict(
                    mode='speaker_embedding' if tts_speaker_embedding else 'reference_transcript',
                    cached=tts_cached_voice, reference_sha256=reference_identity['sha256']), indent=2) + '\n')
        if microphone:
            from duplex_v2.speech import NemotronListener, SemanticListener

            listener_port = await service_port(speaker_job, 18128)
            asr_pool = await stack.enter_async_context(ClientSession(timeout=ClientTimeout(total=25)))
            def nemotron_listener(listen_port):
                return NemotronListener(f'http://127.0.0.1:{listen_port}/recognize',
                    f'ws://127.0.0.1:{listen_port}/recognition' if asr_partials else None, session=asr_pool)

            listener = (SemanticListener(f'ws://127.0.0.1:{listener_port}/semantic') if semantic_listener
                        else nemotron_listener(listener_port))
            for replica_port in asr_replica_ports:
                listener_replicas.append(nemotron_listener(await service_port(speaker_job, replica_port)))
        if local_foreground_ready is not None:
            effective_identity = reference_identity
            if voice_bank is not None:
                default_meta = next((m for m in voice_bank.metadata() if m['voice_id'] == voice_bank.default_voice), None)
                if default_meta is not None:
                    effective_identity = dict(sha256=default_meta['sha256'],
                                              permission_sha256=default_meta['permission_sha256'])
            room_ports = [18131, 18127, 18128, *asr_replica_ports] if skip_local_s2 else [18126, 18131, 18127, 18128, *asr_replica_ports]
            raw, trial_identity = local_room_identity(service, effective_identity, secrets.token_hex(16),
                                                      room_ports)
        now = time.time()
        loop = asyncio.get_running_loop()
        lifetime = None if daemon else room_seconds(room_minutes, room_expiry, now=now)
        deadline = None if lifetime is None else loop.time() + lifetime
        qwen = s2_model_label or "Qwen3.6-35B-A3B"
        services = {}
        if not skip_local_s2:
            eff_budget = (
                s2_reasoning_budget
                if s2_reasoning_budget is not None
                else (LOCAL_WORKER_REASONING_TOKENS if model_turns else None)
            )
            services[qwen] = LocalVLLM(
                s2_served_model or "duplex-v2-qwen",
                f"http://127.0.0.1:{relay_port}/v1/chat/completions",
                reasoning_budget=eff_budget,
                reasoning_effort=s2_reasoning_effort,
                session=http,
            )
        if key:
            from portable.context.local_responses_proxy import ProxyServer

            proxy = stack.enter_context(ProxyServer(0, key, scope, out, 8,
                                                    now + lifetime, profile="venus-reasoning"))
            threading.Thread(target=proxy.serve_forever, daemon=True).start()
            stack.push_async_callback(asyncio.to_thread, proxy.shutdown)
            services["GPT-6 Astra"] = AstraProxy(f"http://127.0.0.1:{proxy.server_port}/v1/responses", scope)
        if gemini_key:
            gemini_session = await stack.enter_async_context(ClientSession(timeout=ClientTimeout(total=20)))
            services["Gemini"] = GeminiWorker(gemini_session, gemini_key, max_requests=gemini_max_requests)
        default_provider = next(iter(services))
        timeline = stack.enter_context((out / 'live-timing.jsonl').open('x', buffering=1))

        def audit(event):
            timeline.write(json.dumps(event, sort_keys=True) + '\n')

        audio_router = None
        if audio_router_head is not None:
            from duplex_v2.delegation_utility import AudioComplexityRouterHead

            audio_router = AudioComplexityRouterHead.from_json(audio_router_head)
        app = web.AppRunner(application(services, default_provider, speaker, listener, records, audit,
                                        lookup_delay=lookup_delay, foreground=foreground,
                                        acoustic_endpoint=acoustic_endpoint, prevoice=prevoice,
                                        partial_release=partial_release, model_register=model_register,
                                        trial_identity=trial_identity, model_turns=model_turns,
                                        allowed_origins=allowed_origins, listener_replicas=listener_replicas,
                                        reserve_listener=daemon and microphone,
                                        webrtc_microphone=webrtc_microphone, turn_relay=turn_relay,
                                        webrtc_replies=webrtc_replies, prosody_tags=prosody_tags,
                                        s1_micro_tools=s1_micro_tools, shadow_s2=shadow_s2,
                                        voice_bank=voice_bank, natural_persona=natural_persona,
                                        track_b_engine=track_b_engine, track_b_speaker=track_b_speaker,
                                        speech_eagerness=speech_eagerness, neural_vad=neural_vad, silero_vad_onnx=silero_vad_onnx,
                                        audio_router=audio_router), access_log=None)
        await app.setup()
        stack.push_async_callback(app.cleanup)
        site = web.TCPSite(app, "127.0.0.1", port)
        await site.start()
        if local_foreground_ready is not None:
            (out / 'ready.json').write_bytes(raw)
        print(f"http://127.0.0.1:{port}/", flush=True)
        shutdown = asyncio.Event()
        if daemon:
            loop.add_signal_handler(signal.SIGTERM, shutdown.set)
            stack.callback(loop.remove_signal_handler, signal.SIGTERM)
        missed = 0
        try:
            async with asyncio.timeout_at(deadline):
                while missed < 2:
                    try:
                        await asyncio.wait_for(shutdown.wait(), _SERVICE_HEALTH_INTERVAL_SECONDS)
                    except TimeoutError:
                        pass
                    else:
                        return
                    checks = [check_health(url) for url in health_urls]
                    if foreground_models is not None:
                        checks.append(check_foreground_model())
                    results = await asyncio.gather(*checks, return_exceptions=True)
                    missed = missed + 1 if any(isinstance(result, Exception) for result in results) else 0
        except TimeoutError:
            pass
        if daemon and missed >= 2:
            raise RuntimeError('Local speech or model service health check failed twice')
        if missed:
            print("A remote preview service stopped responding.", flush=True)
