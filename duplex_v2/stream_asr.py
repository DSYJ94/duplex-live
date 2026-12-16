"""Cache-aware Nemotron ASR for already-arrived 16 kHz audio."""
from time import monotonic, sleep


def audio_window(audio, start, end):
    if start >= 0:
        return audio[start:end]
    import numpy as np

    return np.pad(audio[:end], (-start, 0))


def decode(model, processor, audio, language="en-GB", pace=False):
    """Replay already buffered 16 kHz audio with optional real-time pacing."""
    rate = processor.feature_extractor.sampling_rate
    started = monotonic()

    def available(end):
        if pace:
            sleep(max(0.0, started + min(end, len(audio)) / rate - monotonic()))
        return audio

    return decode_windows(model, processor, available, language)


def decode_windows(model, processor, available, language="en-GB", partial=None, *, report_coverage=False):
    """Consume overlapping feature windows while retaining one RNNT state per turn."""
    import torch
    from transformers import TextIteratorStreamer
    from threading import Thread

    processor.set_num_lookahead_tokens(0)
    rate = processor.feature_extractor.sampling_rate
    started = monotonic()

    def features(audio, start, end, first=False, pad_end=0):
        window = audio_window(audio, start, end)
        if pad_end:
            import numpy as np

            window = np.pad(window, (0, pad_end))
        return processor(window, sampling_rate=rate, is_streaming=True,
                         is_first_audio_chunk=first, language=language,
                         return_tensors="pt").to(model.device, dtype=model.dtype)

    first_count = processor.num_samples_first_audio_chunk
    audio = available(first_count)
    if len(audio) < first_count:
        raise ValueError("Audio is shorter than the initial ASR window")
    first = features(audio, 0, first_count, first=True)
    first_frames = processor.num_mel_frames_first_audio_chunk
    hop = processor.feature_extractor.hop_length
    half_fft = processor.feature_extractor.n_fft // 2

    total_samples = 0
    consumed_samples = first_count

    def stream():
        nonlocal total_samples, consumed_samples
        yield first.input_features[:, :first_frames, :]
        if report_coverage:
            streamer.snapshot(coverage=True)
        start = first_frames * hop - half_fft
        count = processor.num_samples_per_audio_chunk
        advance = processor.num_mel_frames_per_audio_chunk * hop
        while True:
            end = start + count
            audio = available(end)
            if end > len(audio):
                total_samples = len(audio)
                # The final chunk can contain new speech even when EOF arrives
                # before a full window. Add one more step of right context so
                # the RNNT can emit the tail without counting padding as audio.
                if total_samples > consumed_samples:
                    consumed_samples = total_samples
                    for tail_start in (start, start + advance):
                        tail_end = tail_start + count
                        padding = min(count, tail_end - total_samples)
                        yield features(audio, tail_start, tail_end, pad_end=padding).input_features
                    if report_coverage:
                        streamer.snapshot(coverage=True)
                return
            consumed_samples = end
            yield features(audio, start, end).input_features
            if report_coverage:
                streamer.snapshot(coverage=True)
            start += advance

    class ArrivalStreamer(TextIteratorStreamer):
        def __init__(self):
            super().__init__(processor.tokenizer, skip_special_tokens=True, timeout=90)
            self.arrived_tokens = []
            self.last_snapshot = ""
            self.reported_samples = 0

        def put(self, value):
            super().put(value)
            if partial is not None:
                tokens = value[0] if len(value.shape) > 1 else value
                self.arrived_tokens.extend(tokens.tolist())
                self.snapshot()

        def snapshot(self, *, coverage=False):
            if partial is None:
                return
            # Display streaming can withhold the last word and punctuation until end().
            text = self.tokenizer.decode(self.arrived_tokens, skip_special_tokens=True).strip()
            changed = text != self.last_snapshot or (coverage and consumed_samples > self.reported_samples)
            if text and changed and "\ufffd" not in text:
                self.last_snapshot = text
                self.reported_samples = consumed_samples
                partial(text, consumed_samples)

    streamer = ArrivalStreamer()
    failure = []

    def generate():
        try:
            with torch.inference_mode():
                model.generate(**(dict(first) | {"input_features": stream(), "streamer": streamer}))
        except Exception as error:
            failure.append(error)
            streamer.end()

    thread = Thread(target=generate, daemon=True)
    thread.start()
    chunks = []
    for text in streamer:
        if text:
            chunks.append((monotonic() - started, text))
    thread.join(timeout=5)
    if failure:
        raise failure[0]
    if thread.is_alive():
        raise RuntimeError("ASR did not deliver a completed text stream")
    if not chunks:
        return {"reported_stream_latency_ms": processor.streaming_latency_ms,
                "audio_seconds": total_samples / rate,
                "text": "", "first_text_s": None, "last_text_s": None}
    return {"reported_stream_latency_ms": processor.streaming_latency_ms,
            "audio_seconds": total_samples / rate,
            "text": "".join(text for _, text in chunks), "first_text_s": chunks[0][0],
            "last_text_s": chunks[-1][0]}

def microphone_audio(receive, aborted=None):
    """Expose a stable 16 kHz prefix as 24 kHz PCM frames arrive."""
    import numpy as np
    from scipy.signal import resample_poly

    input_tail = np.empty(0, dtype=np.float32)
    input_start = written = 0
    final = False
    resampled = np.empty(0, dtype=np.float32)

    def available(end):
        nonlocal final, input_tail, input_start, resampled, written
        while written < end and not final and not (aborted and aborted.is_set()):
            frame = receive()
            final = frame is None
            if not final:
                input_tail = np.concatenate((input_tail, np.frombuffer(frame, dtype='<f4')))
            if not len(input_tail):
                continue
            converted = resample_poly(input_tail, 2, 3)
            # Delay the same 32 samples as the whole-prefix resampler until future audio arrives.
            stable = converted if final else converted[:-32]
            output_start = input_start * 2 // 3
            suffix = stable[written - output_start:]
            total = written + len(suffix)
            if total > len(resampled):
                grown = np.empty(max(total, 2 * len(resampled)), dtype=np.float32)
                grown[:written] = resampled[:written]
                resampled = grown
            resampled[written:total] = suffix
            written = total
            # Keep 48 source samples before the next output to cover the FIR's left wing.
            # Start at a multiple of three to preserve the two-output/three-input phase.
            keep_from = max(input_start, (written // 2 - 16) * 3)
            input_tail = input_tail[keep_from - input_start:]
            input_start = keep_from
        return resampled[:0] if aborted and aborted.is_set() else resampled[:written]

    return available


def nemotron_application(decode_stream, *, audit=None):
    """Expose final-only HTTP and provisional WebSocket recognition on the same decoder."""
    import asyncio
    from queue import SimpleQueue
    from threading import Event
    from aiohttp import WSMsgType, web
    import numpy as np

    lock = asyncio.Lock()

    def trace(mode, accepted, started, frames, finished, decoded, outcome, first_partial=None):
        if audit is None:
            return
        audit(dict(kind='asr_timing', mode=mode, outcome=outcome, frames=frames,
                   queue_ms=round(1000 * (started - accepted), 3),
                   first_partial_ms=None if first_partial is None else round(1000 * (first_partial - started), 3),
                   upload_ms=None if finished is None else round(1000 * (finished - started), 3),
                   finish_to_decode_ms=None if finished is None or decoded is None
                   else round(1000 * max(0, decoded - finished), 3)))

    async def health(_):
        return web.Response()

    async def recognize(request):
        # One model and processor are shared by incoming loopback requests.
        accepted = monotonic()
        async with lock:
            started = monotonic()
            pcm = SimpleQueue()
            aborted = Event()
            available = microphone_audio(pcm.get, aborted)
            job = asyncio.create_task(asyncio.to_thread(decode_stream, available))
            frames = 0
            complete = False
            finished = None
            try:
                async with asyncio.timeout(16):
                    while frame := await request.content.read(7680):
                        if len(frame) < 7680:
                            frame += await request.content.readexactly(7680 - len(frame))
                        frames += 1
                        if frames > 150 or not np.isfinite(np.frombuffer(frame, dtype="<f4")).all():
                            raise ValueError("Invalid microphone frames")
                        pcm.put(frame)
                complete = True
                finished = monotonic()
            except (ValueError, asyncio.IncompleteReadError, ConnectionResetError, TimeoutError) as error:
                raise web.HTTPBadRequest(text="Invalid microphone PCM") from error
            finally:
                if not complete:
                    aborted.set()
                pcm.put(None)
                try:
                    while complete and not job.done() and not aborted.is_set():
                        transport = request.transport
                        if transport is None or transport.is_closing():
                            aborted.set()
                            break
                        await asyncio.wait((job,), timeout=.025)
                except asyncio.CancelledError:
                    aborted.set()
                    raise
                finally:
                    # Drain the short GPU decode before reusing its shared processor.
                    result, = await asyncio.gather(job, return_exceptions=True)
                    outcome = ('disconnected' if not complete or aborted.is_set()
                               else 'error' if isinstance(result, Exception) else 'recognized')
                    trace('http', accepted, started, frames, finished, monotonic(), outcome)
            if isinstance(result, Exception):
                print("ASR failed:", type(result).__name__, str(result)[:200], flush=True)
                raise web.HTTPUnprocessableEntity(text="No usable recognized text")
            return web.json_response({"text": result["text"].strip()})

    async def recognition(request):
        accepted = monotonic()
        socket = web.WebSocketResponse(max_msg_size=8192)
        await socket.prepare(request)
        async with lock:
            started = monotonic()
            pcm = SimpleQueue()
            aborted = Event()
            messages = asyncio.Queue()
            loop = asyncio.get_running_loop()
            input_complete = loop.create_future()
            frames = 0
            finished = decoded_at = first_partial = None

            def partial(text, input_samples=None):
                loop.call_soon_threadsafe(messages.put_nowait, {'kind': 'partial', 'text': text,
                                                               'input_samples': input_samples})

            async def upload():
                nonlocal frames, finished
                try:
                    async with asyncio.timeout(16):
                        async for message in socket:
                            if message.type == WSMsgType.TEXT and message.json() == {'kind': 'finish'}:
                                finished = monotonic()
                                pcm.put(None)
                                input_complete.set_result(True)
                                break
                            if (message.type != WSMsgType.BINARY or len(message.data) != 7680
                                    or frames >= 150 or not np.isfinite(
                                        np.frombuffer(message.data, dtype='<f4')).all()):
                                return
                            pcm.put(message.data)
                            frames += 1
                    if input_complete.done():
                        # The client may give up while the decoder finishes a complete upload.
                        await socket.receive()
                except (ValueError, TimeoutError):
                    pass
                finally:
                    aborted.set()
                    if not input_complete.done():
                        pcm.put(None)
                        input_complete.set_result(False)

            async def decode_turn():
                nonlocal decoded_at
                try:
                    result = await asyncio.to_thread(decode_stream, microphone_audio(pcm.get, aborted), partial=partial)
                    valid = await input_complete
                    final = {'kind': 'recognized', 'text': result['text'].strip()} if valid else {'kind': 'error'}
                except Exception as error:
                    print("ASR ws failed:", type(error).__name__, str(error)[:200], flush=True)
                    final = {'kind': 'error'}
                decoded_at = monotonic()
                await messages.put(final)

            uploaded = asyncio.create_task(upload())
            decoded = asyncio.create_task(decode_turn())
            outcome = 'disconnected'
            try:
                while not socket.closed:
                    event = await messages.get()
                    kind = event['kind']
                    if kind == 'partial' and first_partial is None:
                        first_partial = monotonic()
                    await socket.send_json(event)
                    if kind != 'partial':
                        outcome = kind
                        break
            except ConnectionError:
                pass
            finally:
                if not uploaded.done():
                    aborted.set()
                    if not input_complete.done():
                        pcm.put(None)
                        input_complete.set_result(False)
                    uploaded.cancel()
                await asyncio.gather(uploaded, asyncio.shield(decoded), return_exceptions=True)
                trace('websocket', accepted, started, frames, finished, decoded_at, outcome, first_partial)
        return socket

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/recognize", recognize)
    app.router.add_get("/recognition", recognition)
    return app


def serve(model_path, port=18128):
    from functools import partial
    import json
    from aiohttp import web
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor

    # Small per-frame CPU feature operations are slower with the node-wide pool.
    torch.set_num_threads(min(2, torch.get_num_threads()))
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForRNNT.from_pretrained(model_path, local_files_only=True).to("cuda").eval()
    def audit(receipt):
        print(json.dumps(receipt, separators=(',', ':')), flush=True)

    web.run_app(nemotron_application(partial(decode_windows, model, processor, report_coverage=True), audit=audit),
                host="127.0.0.1", port=port, access_log=None)


def semantic_application(listener):
    """Expose Kyutai's pause head and decoded text on the arrived-audio clock."""
    import asyncio
    from aiohttp import web, WSMsgType
    from evals.duplex_endpoint import TurnEndpoint
    import numpy as np

    lock = asyncio.Lock()

    async def health(_):
        return web.Response()

    async def recognize(request):
        socket = web.WebSocketResponse(max_msg_size=8192)
        await socket.prepare(request)
        policy = TurnEndpoint(listener.spm.decode)
        async with lock:
            with listener.session():
                listener.reset()
                frames = 0
                async for message in socket:
                    if message.type == WSMsgType.TEXT and message.json() == {'kind': 'finish'}:
                        text = listener.spm.decode(policy.tokens).strip()
                        await socket.send_json({'kind': 'recognized', 'text': text, 'endpoint': 'capture_end'})
                        break
                    if message.type != WSMsgType.BINARY or len(message.data) != 7680 or frames >= 150:
                        await socket.close(code=1003)
                        break
                    audio = np.frombuffer(message.data, dtype='<f4')
                    if not np.isfinite(audio).all() or np.abs(audio).max() > 1:
                        await socket.close(code=1003)
                        break
                    frames += 1
                    step = listener.step(audio, verify_input=False)
                    score = None if step['heads'] is None else step['heads'][2][0]
                    rms = float(np.sqrt(np.mean(audio**2)))
                    decision = policy.update(step['token'], score, rms, frames * .08)
                    if utterance := decision['utterance']:
                        await socket.send_json({'kind': 'recognized', 'text': utterance['text'],
                                                'endpoint': 'semantic'})
                        break
        return socket

    app = web.Application()
    app.router.add_get('/health', health)
    app.router.add_get('/semantic', recognize)
    return app


def serve_semantic(assets, mimi_approval, port=18128):
    from aiohttp import web
    from evals.kyutai_stt_probe import StreamingListener

    model = StreamingListener(assets, mimi_approval)
    web.run_app(semantic_application(model), host='127.0.0.1', port=port, access_log=None)
