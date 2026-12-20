"""Loopback speech synthesis and streaming recognition clients."""
import asyncio
import base64
from contextlib import aclosing, nullcontext
import hashlib
import re

import aiohttp
from duplex_v2.foreground_contract import BACKCHANNEL, MAX_HOLD_MS, PROBE_PAUSE_MS, WAIT


_SENTENCE_END = re.compile(r"[.!?][\x22”’)]*(?=\s)")
_STREAM_BOUNDARY = re.compile(r"[.!?][\x22”’)]*(?=\s|$)|[,;:](?=\s)")
_SHORT_FORMS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.", "e.g.", "i.e."}
_OPEN_TURN_WORDS = frozenset(
    'a an the of for to and or but with from in by because if than when which that plus minus times um uh er erm'.split())
_QUESTION_WORDS = frozenset('what when where which who why how'.split())
_QUESTION_STARTS = _QUESTION_WORDS | frozenset('can could would should is are do does did'.split())


def _is_cataphoric_setup(text):
    """Track A only. A short introductory clause still needs its spoken payload."""
    words = ' '.join(re.findall(r"[a-z0-9]+", text.casefold()))
    return bool(re.fullmatch(
        r'(?:(?:can|could|would) you )?(?:please )?'
        r'(?:(?:delegate|calculate|solve|check) (?:this|the following)'
        r'(?: calculation| problem| question| task)?|'
        r'here (?:is|are) (?:the |my |a )?(?:calculation|numbers|question|problem)|'
        r'work (?:this|it) out)(?: for me)?', words))



def split_complete_sentences(buffer, *, stream=False, first_clause=False):
    """Keep the unfinished tail until a boundary or the explicit stream terminator."""
    start = 0
    sentences = []
    pattern = _STREAM_BOUNDARY if stream else _SENTENCE_END
    for match in pattern.finditer(buffer):
        prefix = buffer[start:match.end()].strip()
        word = prefix.split()[-1].strip("\"”’)")
        mark = match[0][0]
        if mark in ',;:' and (not first_clause or sentences or len(prefix.split()) < 8):
            continue
        if mark == '.' and match.end() == len(buffer) and re.search(r'\d\.$', prefix):
            continue  # The next delta may make this a decimal.
        if match[0].startswith(".") and (word.lower() in _SHORT_FORMS
                or re.fullmatch(r"(?:[A-Za-z]\.)+", word)):
            continue
        sentences.append(prefix)
        start = match.end()
    return sentences, buffer[start:]


def microphone_energy(frame):
    """Measure the eight arrival-ordered 10 ms windows used by the browser VAD."""
    import numpy as np

    if len(frame) != 1920 or not np.isfinite(frame).all() or np.abs(frame).max() > 1:
        raise ValueError('Invalid 80 ms microphone frame')
    return np.mean(frame.reshape(8, 240)**2, axis=1)


class PartialTurnEndpoint:
    """Experimental release policy on already-received microphone and recognizer frames."""

    def __init__(self, *, model_driven=False, track_prosody=False):
        self.model_driven = model_driven
        self.frames = self.quiet = self.last_voice = 0
        self.text = ''
        self.input_samples = None
        self.foreground = False
        self.word_count = 0
        self.open_tail = False
        self.unpunctuated_question = False
        self._prosody = None
        if track_prosody:
            from duplex_v2.prosody import ProsodyTracker

            self._prosody = ProsodyTracker()

    def prosody_tag(self):
        return self._prosody.format_tag() if self._prosody is not None else None

    def partial(self, text, input_samples, foreground):
        text = text.strip()
        if self.model_driven:
            if text and type(input_samples) is int and (self.input_samples is None or input_samples >= self.input_samples):
                self.text, self.input_samples = text, input_samples
            return
        if text and text != self.text:
            self.text, self.input_samples, self.foreground = text, input_samples, foreground
            words = re.findall(r"[a-z0-9]+", text.casefold())
            self.word_count = len(words)
            self.open_tail = bool(words and (words[-1] in _OPEN_TURN_WORDS or not text.endswith(('.', '?', '!'))))
            self.unpunctuated_question = (
                self.word_count >= 4 and words[-1] not in _OPEN_TURN_WORDS and not text.endswith(('.', '?', '!'))
                and (words[0] in _QUESTION_STARTS or not _QUESTION_WORDS.isdisjoint(words[:-2])))

    def fresh(self):
        return (type(self.input_samples) is int and 0 < self.input_samples <= self.frames * 1280
                and self.input_samples > (self.last_voice - 1) * 1280)

    def evidence(self):
        """Return timing and policy inputs without microphone content."""
        return dict(partial_frames=self.frames, partial_quiet_frames=self.quiet,
                    partial_last_voiced_frame=self.last_voice,
                    partial_input_samples=self.input_samples if type(self.input_samples) is int else None,
                    partial_fresh=self.fresh(), partial_word_count=self.word_count,
                    partial_open_tail=self.open_tail, partial_question_mark=self.text.endswith('?'),
                    partial_foreground=self.foreground)

    def can_prepare(self):
        return self.foreground and self.quiet >= 2 and self.fresh() and self.unpunctuated_question

    def model_probe(self):
        if not self.last_voice or self.quiet * 80 < PROBE_PAUSE_MS:
            return None
        at_limit = self.quiet * 80 >= MAX_HOLD_MS
        if self.input_samples is None or not self.last_voice * 1280 <= self.input_samples <= self.frames * 1280:
            return None
        return (self.last_voice, self.text, min(self.quiet * 80, MAX_HOLD_MS)) if self.text else None

    def observe(self, raw):
        import numpy as np

        frame = np.frombuffer(raw, dtype='<f4')
        energy = microphone_energy(frame)
        if self._prosody is not None:
            self._prosody.observe(frame)
        self.frames += 1
        # Match the browser's sustain detector so a soft syllable invalidates old text.
        if np.count_nonzero(energy >= .008**2) >= 2:
            self.quiet, self.last_voice = 0, self.frames
            return None
        self.quiet += 1
        if self.model_driven or not self.last_voice or self.quiet < 3:
            return None

        if self.fresh():
            if self.open_tail and self.quiet < 34:
                return None
            if self.foreground and self.word_count >= 4 and not self.open_tail and self.text.endswith('?'):
                return 'partial_question'
        return 'quiet_fallback' if self.quiet >= 12 else None


async def foreground_events(stream, *, allow_live_fallbacks=False):
    """Decode action markers before exposing content and assemble one complete tool call."""
    prefix, mode, tool_name, arguments = '', None, '', ''
    tool_seen, finish = False, None
    async with aclosing(stream):
        async for choice in stream:
            if finish is not None:
                raise ValueError('Foreground choice continued after its terminal event')
            delta = choice['delta']
            text = delta.get('content') or ''
            if mode is None and text:
                prefix = (prefix + text).lstrip()
                if prefix.startswith(WAIT):
                    normalized_wait = prefix.rstrip(' \t\r\n.,!?;:') if allow_live_fallbacks else prefix
                    if normalized_wait != WAIT or tool_seen or delta.get('tool_calls'):
                        raise ValueError('Wait action included extra output')
                    yield 'wait', None
                    return
                if prefix.startswith(BACKCHANNEL):
                    mode, text = 'backchannel', prefix[len(BACKCHANNEL):].lstrip()
                    yield 'backchannel', None
                elif prefix and not any(marker.startswith(prefix) for marker in (WAIT, BACKCHANNEL)):
                    mode, text = 'speak', prefix
                else:
                    text = ''
            if text:
                if tool_seen or WAIT in text or BACKCHANNEL in text:
                    raise ValueError('Unexpected foreground text after the action')
                yield 'text', text
            for item in delta.get('tool_calls') or ():
                fn_name = item.get('function', {}).get('name') or ''
                if allow_live_fallbacks and item.get('index') == 0 and mode in (None, 'pending_tool'):
                    tool_seen = True
                    tool_name += fn_name
                    arguments += item.get('function', {}).get('arguments') or ''
                    if len(arguments) > 8192 or len(tool_name) > 64:
                        raise ValueError('Foreground tool exceeded bounds')
                    if 'stay_silent'.startswith(tool_name) and not arguments:
                        mode = 'silent_tool' if tool_name == 'stay_silent' else 'pending_tool'
                    elif tool_name == 'stay_silent':
                        mode = 'silent_tool'
                    else:
                        mode = 'speak'
                        bridge = prefix or 'Let me check that.'
                        prefix = ''
                        yield 'text', bridge
                    continue
                if item.get('index') != 0 or mode == 'backchannel' or not mode:
                    raise ValueError('Expected one tool call after a spoken bridge')
                tool_seen = True
                tool_name += fn_name
                arguments += item.get('function', {}).get('arguments') or ''
                if len(arguments) > 8192 or len(tool_name) > 64:
                    raise ValueError('Foreground tool exceeded bounds')
            finish = choice.get('finish_reason')
    if finish == 'tool_calls' and tool_seen:
        if mode == 'pending_tool' and tool_name != 'stay_silent':
            yield 'text', prefix or 'Let me check that.'
        yield 'tool', (tool_name, arguments)
    elif finish != 'stop' or mode is None or tool_seen:
        raise ValueError('Incomplete foreground decision')


class PreparedSpeech:
    """Hold the first packets of one provisional sentence without publishing them."""

    def __init__(self, speaker, text):
        self.speaker, self.text = speaker, text
        self.buffer = asyncio.Queue(maxsize=3)
        self.task = asyncio.create_task(self._produce())

    async def _produce(self):
        try:
            async with aclosing(self.speaker.frames(self.text)) as frames:
                async for frame in frames:
                    await self.buffer.put(frame)
        except Exception as error:
            await self.buffer.put(error)
        else:
            await self.buffer.put(None)

    async def frames(self):
        emitted = False
        while (item := await self.buffer.get()) is not None:
            if isinstance(item, Exception):
                if emitted:
                    raise item
                break
            emitted = True
            yield item
        if not emitted:
            async with aclosing(self.speaker.frames(self.text)) as frames:
                async for frame in frames:
                    yield frame

    def cancel(self):
        self.task.cancel()

    async def close(self):
        self.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class QwenSpeaker:
    def __init__(self, endpoint, reference, identity, *, session=None, speaker_embedding=False):
        source = reference.read_bytes()
        if hashlib.sha256(source).hexdigest() != identity["sha256"]:
            raise ValueError("TTS reference changed")
        self.endpoint = endpoint
        self.session = session
        self.request = {
            "model": "duplex-v2-tts", "language": "English", "task_type": "Base",
            "response_format": "pcm", "stream_format": "audio", "stream": True,
            "ref_audio": "data:audio/wav;base64," + base64.b64encode(source).decode("ascii"),
            "ref_text": identity["transcript"], "max_new_tokens": 512,
        }
        if speaker_embedding:
            self.request.pop("ref_text")
            self.request["x_vector_only_mode"] = True

    @classmethod
    async def cached(cls, endpoint, reference, identity, *, session, speaker_embedding=False):
        from yarl import URL

        speaker = cls(endpoint, reference, identity, session=session, speaker_embedding=speaker_embedding)
        consent = identity["permission_sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", consent):
            raise ValueError("Named speech conditioning requires a verified permission receipt")
        transcript = speaker.request.pop("ref_text", "").strip()
        if not speaker_embedding and not transcript:
            raise ValueError("Named in-context conditioning requires a transcript")
        encoded_audio = speaker.request.pop("ref_audio").partition(",")[2]
        source = base64.b64decode(encoded_audio)
        # The pinned upload API selects embedding-only from absence of a stored transcript.
        mode = b"\0speaker-embedding\0" if speaker_embedding else b""
        version = hashlib.sha256(source + mode + transcript.encode() + consent.encode()).hexdigest()
        name = f"duplex-{version[:24]}"
        form = aiohttp.FormData()
        form.add_field("audio_sample", source, filename="reference.wav", content_type="audio/wav")
        form.add_field("consent", consent)
        form.add_field("name", name)
        if transcript:
            form.add_field("ref_text", transcript)
        voices = URL(endpoint).with_path("/v1/audio/voices")
        async with session.post(voices, data=form, allow_redirects=False) as response:
            response.raise_for_status()
            receipt = await response.json()
        voice = receipt.get("voice", {})
        if (receipt.get("success") is not True or voice.get("name") != name
                or voice.get("consent") != consent or voice.get("ref_text") != (transcript or None)
                or voice.get("file_size") != len(source)):
            raise RuntimeError("TTS voice registration did not confirm the submitted reference")
        speaker.request["voice"] = name
        # Drain synthesis so the model has built the conditioning before the room opens.
        non_silent = False
        async for packet in speaker.frames("Hello."):
            non_silent |= any(packet)
        if not non_silent:
            raise RuntimeError("Named TTS voice warm-up returned silent PCM")
        return speaker

    async def frames(self, text):
        import numpy as np

        full_packet = 1920 * 2
        startup_packet = 480 * 2
        size = startup_packet
        emitted = 0
        pending = bytearray()
        pool = (nullcontext(self.session) if self.session is not None
                else aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75)))
        async with pool as session:
            for attempt in range(2):
                try:
                    async with session.post(self.endpoint, json={**self.request, "input": text},
                                            allow_redirects=False) as response:
                        response.raise_for_status()
                        async for chunk in response.content.iter_chunked(full_packet):
                            pending.extend(chunk)
                            while len(pending) >= size:
                                samples = np.frombuffer(bytes(pending[:size]), dtype="<i2")
                                del pending[:size]
                                emitted += size
                                yield (samples.astype("<f4") / 32768).tobytes()
                                if emitted >= full_packet:
                                    size = full_packet
                    break
                except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError):
                    if attempt or emitted:
                        raise
                    # The failed connection may have supplied a partial first packet.
                    pending.clear()
        if pending:
            if len(pending) % 2:
                raise ValueError("Incomplete signed PCM sample")
            samples = np.frombuffer(bytes(pending), dtype="<i2")
            yield (samples.astype("<f4") / 32768).tobytes()


class NemotronListener:
    finish_idle_seconds = 2.5
    finish_max_seconds = 8

    def __init__(self, endpoint, partial_endpoint=None, *, session=None):
        self.endpoint = endpoint
        self.partial_endpoint = partial_endpoint
        self.session = session

    async def recognize_stream(self, frames):
        pool = (nullcontext(self.session) if self.session is not None
                else aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)))
        async with pool as session:
            async with session.post(self.endpoint, data=frames, allow_redirects=False) as response:
                response.raise_for_status()
                result = await response.json()
        return result["text"]

    async def recognize_with_partials(self, frames, on_partial):
        received = []
        pending = asyncio.Queue()

        async def collect():
            try:
                async for frame in frames:
                    received.append(frame)
                    pending.put_nowait(frame)
            finally:
                pending.put_nowait(None)

        async def incremental_frames():
            while (frame := await pending.get()) is not None:
                yield frame

        async def replay_frames():
            for frame in received:
                yield frame

        collecting = asyncio.create_task(collect())
        try:
            try:
                return await self._recognize_incrementally(incremental_frames(), on_partial)
            except (aiohttp.ClientError, TimeoutError, ValueError):
                # Keep collecting until release, even when provisional recognition disconnects.
                await collecting
                return await self.recognize_stream(replay_frames())
        finally:
            collecting.cancel()
            await asyncio.gather(collecting, return_exceptions=True)

    async def _recognize_incrementally(self, frames, on_partial):
        pool = (nullcontext(self.session) if self.session is not None
                else aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)))
        async with pool as session:
            # The final-only retry must not wait for an unresponsive recognizer to close.
            close_budget = aiohttp.ClientWSTimeout(ws_close=.35)
            async with session.ws_connect(self.partial_endpoint, timeout=close_budget, max_msg_size=16_384) as socket:
                async with asyncio.timeout(16) as timeout:
                    loop = asyncio.get_running_loop()
                    finish_deadline = None
                    last_sample = 0

                    async def upload():
                        nonlocal finish_deadline
                        async for frame in frames:
                            await socket.send_bytes(frame)
                        finished_at = loop.time()
                        finish_deadline = finished_at + self.finish_max_seconds
                        timeout.reschedule(finished_at + self.finish_idle_seconds)
                        await socket.send_json({'kind': 'finish'})

                    sending = asyncio.create_task(upload())
                    try:
                        async for message in socket:
                            if message.type != aiohttp.WSMsgType.TEXT:
                                break
                            event = message.json()
                            if event.get('kind') == 'partial' and isinstance(event.get('text'), str):
                                sample = event.get('input_samples')
                                if type(sample) is int and sample > last_sample:
                                    last_sample = sample
                                    if finish_deadline is not None:
                                        timeout.reschedule(min(finish_deadline, loop.time() + self.finish_idle_seconds))
                                on_partial(event['text'], sample)
                            elif event.get('kind') == 'recognized' and isinstance(event.get('text'), str):
                                await sending
                                return event['text']
                            else:
                                break
                    finally:
                        sending.cancel()
                        await asyncio.gather(sending, return_exceptions=True)
        raise ValueError('Invalid incremental ASR response')


class SemanticListener:
    semantic_endpoint = True

    def __init__(self, endpoint):
        self.endpoint = endpoint

    async def recognize_stream(self, frames):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as session:
            async with session.ws_connect(self.endpoint, max_msg_size=16_384) as socket:
                async def upload():
                    async for frame in frames:
                        await socket.send_bytes(frame)
                    await socket.send_json({'kind': 'finish'})

                send = asyncio.create_task(upload())
                receive = asyncio.create_task(socket.receive_json())
                try:
                    async with asyncio.timeout(16):
                        done, _ = await asyncio.wait((send, receive), return_when=asyncio.FIRST_COMPLETED)
                        if send in done:
                            await send
                        result = await receive
                finally:
                    for task in (send, receive):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(send, receive, return_exceptions=True)
                if (not isinstance(result, dict) or result.get('kind') != 'recognized'
                        or not isinstance(result.get('text'), str)
                        or result.get('endpoint') not in ('semantic', 'capture_end')):
                    raise ValueError('Invalid semantic listener result')
                return result
