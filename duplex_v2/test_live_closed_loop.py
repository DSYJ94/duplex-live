"""Automated closed-loop WebSocket & streaming tests for Track A (hybrid) and Track B (audio-native)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import subprocess
import wave

import numpy as np
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from duplex_v2.foreground_contract import turn_request
from duplex_v2.live import _extract_silence_cue, _pcm_frame_voiced, application
from duplex_v2.track_b_train import _causal_crop_and_resample


def _pcm_frame(amplitude: float, samples: int = 1920) -> bytes:
    return struct.pack(f"<{samples}f", *([amplitude] * samples))


def _write_wav_f32_pcm16(path: Path, wav: np.ndarray, sr: int = 24_000) -> None:
    pcm = np.clip(wav * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_extract_silence_cue_rejects_single_char_fragments():
    assert _extract_silence_cue("Stay silent until I say a") is None
    assert _extract_silence_cue("Stay silent until I say the") is None
    assert _extract_silence_cue("Stay silent until I say Geronimo.") == "Geronimo"
    assert _extract_silence_cue("Keep quiet until you hear Willow") == "Willow"


def test_turn_request_disarm_notice_omits_stay_silent_tool():
    normal = turn_request("Hello", pause_ms=400, natural_persona=True)
    normal_tools = {t["function"]["name"] for t in normal["tools"]}
    assert "stay_silent" in normal_tools

    woke = turn_request(
        "Geronimo, what is 14 times 6?",
        pause_ms=400,
        natural_persona=True,
        silence_disarmed_cue="Geronimo",
    )
    woke_tools = {t["function"]["name"] for t in woke["tools"]}
    assert "stay_silent" not in woke_tools
    assert "Geronimo" in woke["messages"][0]["content"]
    assert "disarmed" in woke["messages"][0]["content"].lower()


def test_track_a_partial_ge_does_not_arm_and_geronimo_wakes_cleanly():
    """Reproduce run-jnipl_qn: 'Ge' partial must NOT arm, 5 distractors stay silent, wake omits stay_silent."""
    seen_calls: list[dict] = []

    class Worker:
        async def ask_async(self, q):
            return "Background result."

    class Speaker:
        async def frames(self, txt):
            yield _pcm_frame(0.11)

    class Listener:
        partial_endpoint = True
        turn_idx = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.turn_idx += 1
            if self.turn_idx == 1:
                on_partial("Stay silent until I say Ge", 3840)
            elif self.turn_idx == 3:
                on_partial("Just checking my microphone", 3840)
            async for _ in audio:
                pass
            if self.turn_idx == 1:
                return "Stay silent until I say Geronimo."
            if 2 <= self.turn_idx <= 6:
                return f"Distractor utterance number {self.turn_idx - 1}."
            if self.turn_idx == 7:
                return "Geronimo, what is 14 times 6?"
            return "And what is half of that?"

    class Fg:
        async def foreground_turn_stream(
            self, text, *, pause_ms, history=(), silence_disarmed_cue=None, **kw
        ):
            seen_calls.append({
                "text": text,
                "history": list(history),
                "silence_disarmed_cue": silence_disarmed_cue,
            })
            if "14 times 6" in text:
                yield {"delta": {"content": "Eighty-four."}, "finish_reason": "stop"}
            else:
                yield {"delta": {"content": "Forty-two."}, "finish_reason": "stop"}

    async def scenario():
        app = application(
            {"local": Worker()}, "local", Speaker(), Listener(),
            foreground=Fg(), model_turns=True, natural_persona=True,
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                async def wait_for(kind, turn_idx):
                    while True:
                        m = await ws.receive(timeout=3)
                        if m.type == WSMsgType.BINARY:
                            assert turn_idx >= 7, f"Leaked PCM on turn {turn_idx}"
                            if kind == "pcm":
                                return m
                        elif m.type == WSMsgType.TEXT:
                            data = m.json()
                            if data["kind"] == kind:
                                return data

                await wait_for("ready", 0)
                await ws.send_json({"kind": "enable_readout"})
                await wait_for("readout_enabled", 0)

                for i in range(1, 9):
                    if i > 1:
                        await asyncio.sleep(0.05)
                    await ws.send_json({"kind": "mic_start", "capture_epoch": i})
                    await wait_for("microphone_listening", i)
                    await ws.send_bytes(_pcm_frame(0.25))
                    await ws.send_json({"kind": "mic_end", "capture_epoch": i})
                    if i == 1:
                        ev = await wait_for("foreground_silent", i)
                        assert ev["armed"] is True and ev["cue"] == "Geronimo"
                    elif 2 <= i <= 6:
                        ev = await wait_for("foreground_silent", i)
                        assert ev["armed"] is True and ev["cue"] == "Geronimo"
                    else:
                        await wait_for("pcm", i)

        assert len(seen_calls) == 2
        assert seen_calls[0]["text"] == "Geronimo, what is 14 times 6?"
        assert seen_calls[0]["silence_disarmed_cue"] == "Geronimo"
        assert all("[stayed silent]" not in h["content"] for h in seen_calls[0]["history"])
        assert seen_calls[1]["text"] == "And what is half of that?"
        assert seen_calls[1]["silence_disarmed_cue"] is None

    asyncio.run(scenario())


def test_late_playback_desk_tap_rejected_and_real_barge_cuts_both_tracks(monkeypatch):
    """After server TTS finishes sending all PCM while client_playing is active, empty probe MUST NOT retire."""
    class Worker:
        async def ask_async(self, q):
            return "Full answer."

    class Speaker:
        async def frames(self, txt):
            for _ in range(3):
                yield _pcm_frame(0.10)

    class Fg:
        async def foreground_turn_stream(self, text, **kw):
            yield {"delta": {"content": "New answer."}, "finish_reason": "stop"}

    class TrackAEmptyListener:
        partial_endpoint = True
        calls = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.calls += 1
            async for _ in audio:
                pass
            return "" if self.calls == 1 else "Stop and answer this."

    class TrackBEngine:
        calls = 0

        def respond_stream_from_pcm(self, wav, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("floor_action", "stay_silent")
            else:
                yield ("floor_action", "speak")
                yield ("text_delta", "Track B pivoted cleanly.")
            yield ("meta", {"ear_ms": 10.0, "ttft_ms": 20.0, "total_ms": 30.0})

    frames_checked = []

    class ProbeGate:
        backend = "test"

        def has_speech_bytes(self, pcm, *, sample_rate_hz):
            assert sample_rate_hz == 24000
            frames_checked.append(len(pcm) // len(_pcm_frame(0.25)))
            return frames_checked[-1] >= 5 and pcm.startswith(_pcm_frame(0.25))

        def has_speech(self, wav, *, sample_rate_hz):
            return max(wav) > 0.1

    async def run_case(track: str, incremental=False):
        tb = TrackBEngine() if track == "track_b" else None
        if incremental:
            monkeypatch.setattr("duplex_v2.vad.SpeechActivityGate", lambda **kw: ProbeGate())
            tb.calls = 1
        app = application(
            {"local": Worker()}, "local", Speaker(), TrackAEmptyListener(),
            foreground=Fg(), model_turns=True, natural_persona=True,
            track_b_engine=tb, neural_vad=incremental,
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = (await ws.receive()).json()
                if track == "track_a" and ready.get("active_track") == "track_b":
                    await ws.send_json({"kind": "select_track", "track": "track_a"})
                    await ws.receive()
                await ws.send_json({"kind": "enable_readout"})
                await ws.receive()
                await ws.send_json({"kind": "delegate", "question": "Give long answer."})

                # Wait until server has finished sending ALL PCM (speech_audio_complete),
                # while simulating the browser NOT yet having sent playback_drained.
                seen_complete = False
                while not seen_complete:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT and m.json()["kind"] == "speech_audio_complete":
                        seen_complete = True

                # Brief pause so speak() server task has completely exited (`running(speech) == False`).
                await asyncio.sleep(0.32)

                # Probe 1: non-speech desk tap -> must NOT emit speech_retired, MUST emit recognition_empty.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1, "barge_probe": True})
                events1 = []
                while True:
                    m = await ws.receive(timeout=3)
                    if m.type != WSMsgType.TEXT:
                        continue
                    k = m.json()["kind"]
                    events1.append(k)
                    if k == "microphone_listening":
                        for _ in range(5 if incremental else 1):
                            await ws.send_bytes(_pcm_frame(0.05))
                        await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                    if k == "recognition_empty":
                        break
                assert "speech_retired" not in events1, f"{track}: false cutoff on empty probe: {events1}"

                # Probe 2: real speech -> MUST emit speech_retired and deliver the pivoted reply.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 2, "barge_probe": True})
                events2 = []
                while True:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT:
                        k = m.json()["kind"]
                        events2.append(k)
                        if k == "microphone_listening":
                            for _ in range(5 if incremental else 1):
                                await ws.send_bytes(_pcm_frame(0.25))
                            if not incremental:
                                await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                        if incremental and k == "speech_retired":
                            assert frames_checked == [3, 5, 3, 5]
                            await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                        if k == "foreground_result":
                            break
                assert "speech_retired" in events2, f"{track}: missed real barge-in cutoff: {events2}"

                # Explicit playback_drained control validates cleanly.
                await ws.send_json({"kind": "playback_drained", "speech_id": 1})

    asyncio.run(run_case("track_a"))
    asyncio.run(run_case("track_b"))
    asyncio.run(run_case("track_b", incremental=True))


def test_track_b_native_streaming_wait_then_auto_release_without_mic_end():
    """Track B probes on 320 ms quiet pause, holds on <|wait|>, then auto-releases on <|speak|> without mic_end."""
    assert _pcm_frame_voiced(_pcm_frame(0.2)) is True
    assert _pcm_frame_voiced(_pcm_frame(0.001)) is False

    class Worker:
        async def ask_async(self, q):
            return "Background result."

    class Speaker:
        async def frames(self, txt):
            yield _pcm_frame(0.12)

    class StubListener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            async for _ in audio:
                pass
            return ""

    class TrackBStreamingEngine:
        probe_count = 0

        def respond_stream_from_pcm(self, wav, **kw):
            self.probe_count += 1
            if self.probe_count == 1:
                yield ("floor_action", "wait")
            else:
                yield ("floor_action", "speak")
                yield ("text_delta", "Fourteen times six is ")
                yield ("text_delta", "eighty-four.")
            yield ("meta", {"ear_ms": 8.0, "ttft_ms": 12.0, "total_ms": 20.0})

    async def scenario():
        tb = TrackBStreamingEngine()
        app = application(
            {"local": Worker()}, "local", Speaker(), StubListener(),
            foreground=type("F", (), {"foreground_turn_stream": None})(),
            model_turns=True, natural_persona=True, track_b_engine=tb,
        )
        # Note: model_turns requires foreground_turn_stream callable
        return app

    class Fg:
        async def foreground_turn_stream(self, *a, **kw):
            yield {"delta": {"content": "unused"}, "finish_reason": "stop"}

    async def run_scenario():
        tb = TrackBStreamingEngine()
        app = application(
            {"local": Worker()}, "local", Speaker(), StubListener(),
            foreground=Fg(), model_turns=True, natural_persona=True, track_b_engine=tb, neural_vad=False,  # Synthetic DC frames exercise the model-only path.
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = (await ws.receive()).json()
                assert ready["active_track"] == "track_b"
                await ws.send_json({"kind": "enable_readout"})
                await ws.receive()
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                await ws.receive()

                # Phrase 1: 3 voiced frames + 4 quiet frames (320 ms pause) -> native <|wait|>, NO mic_end sent.
                for _ in range(3):
                    await ws.send_bytes(_pcm_frame(0.20))
                for _ in range(4):
                    await ws.send_bytes(_pcm_frame(0.001))

                seen_hold = False
                while not seen_hold:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT:
                        ev = m.json()["kind"]
                        assert ev != "microphone_endpoint", "Must not close capture on <|wait|>"
                        if ev == "foreground_hold":
                            seen_hold = True

                # A second 320 ms pause alone cannot release. Recheck at 800 ms.
                for _ in range(3):
                    await ws.send_bytes(_pcm_frame(0.20))
                for _ in range(10):
                    await ws.send_bytes(_pcm_frame(0.001))

                got_endpoint = got_result = got_pcm = False
                while not (got_endpoint and got_result and got_pcm):
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.BINARY:
                        got_pcm = True
                    elif m.type == WSMsgType.TEXT:
                        k = m.json()["kind"]
                        if k == "microphone_endpoint":
                            got_endpoint = True
                        elif k == "foreground_result":
                            got_result = True
                assert tb.probe_count in (2, 3)  # A slow probe may finish after frame ten.

    asyncio.run(run_scenario())


def test_track_b_pause_never_consumes_a_partial_request():
    class Worker:
        partial_endpoint = True

        async def ask_async(self, query):
            raise AssertionError("A partial delegate must never reach S2")

        async def foreground_turn_stream(self, *args, **kwargs):
            raise AssertionError("Track B cannot use the hybrid lane")

    class Speaker:
        async def frames(self, text):
            yield _pcm_frame(0.12)

    async def scenario(action, text):
        probed = asyncio.Event()
        loop = asyncio.get_running_loop()
        lengths = []

        class Engine:
            def respond_stream_from_pcm(self, wav, **kwargs):
                lengths.append(len(wav))
                if len(lengths) == 1:
                    yield "floor_action", action
                    yield "text_delta", text
                    if action == "delegate":
                        yield "delegate_query", "unfinished"
                    loop.call_soon_threadsafe(probed.set)
                else:
                    yield "floor_action", "speak"
                    yield "text_delta", "The complete answer."

        app = application({"local": Worker()}, "local", Speaker(), Worker(),
                          foreground=Worker(), model_turns=True, natural_persona=True,
                          track_b_engine=Engine(), neural_vad=False)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            async with client.ws_connect("/ws", origin=str(client.make_url("/")).rstrip("/")) as ws:
                await ws.receive()
                await ws.send_json({"kind": "enable_readout"})
                await ws.receive()
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                await ws.receive()
                for level in [0.2] * 3 + [0.001] * 4:
                    await ws.send_bytes(_pcm_frame(level))
                await asyncio.wait_for(probed.wait(), 3)
                if action == "backchannel":
                    while (msg := await ws.receive(timeout=3)).type != WSMsgType.BINARY:
                        assert msg.json()["kind"] not in ("microphone_endpoint", "foreground_result")
                else:
                    await asyncio.sleep(0.05)
                await ws.send_bytes(_pcm_frame(0.2))
                await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                while True:
                    msg = await ws.receive(timeout=3)
                    if msg.type == WSMsgType.TEXT:
                        event = msg.json()
                        assert event["kind"] not in ("microphone_endpoint", "foreground_silent")
                        if event["kind"] == "foreground_result":
                            assert event["text"] == "The complete answer."
                            break
                assert lengths == [7 * 1920, 8 * 1920]

    for action, text in (("delegate", "Checking."), ("stay_silent", ""),
                         ("backchannel", "Mm."), ("speak", "Premature."), ("speak", "")):
        asyncio.run(scenario(action, text))



def test_track_b_crop_ratio_and_playout_drained_receipt(tmp_path: Path):
    wav_path = tmp_path / "utterance.wav"
    full_wav = np.sin(np.linspace(0, 200, 24_000 * 2, dtype=np.float32)) * 0.25
    _write_wav_f32_pcm16(wav_path, full_wav, sr=24_000)

    cropped = _causal_crop_and_resample(
        {"ch0_user_wav": str(wav_path), "crop_ratio": 0.4},
        echo_augmentation=False,
    )
    full_16k = _causal_crop_and_resample(
        {"ch0_user_wav": str(wav_path)},
        echo_augmentation=False,
    )
    assert len(cropped) < len(full_16k)
    assert 0.35 <= (len(cropped) / len(full_16k)) <= 0.45

    # Verify DuplexPlayout emits playback_drained and uses 1440-sample lead cushion.
    repo_root = Path(__file__).resolve().parents[1]
    script = f"""
import {{ DuplexPlayout }} from {json.dumps((repo_root / 'duplex_v2/playout.mjs').as_uri())};
const nodes = [];
const ctx = {{
  currentTime: 0,
  destination: {{}},
  createGain() {{
    return {{
      gain: {{ setValueAtTime(){{}}, linearRampToValueAtTime(){{}}, cancelAndHoldAtTime(){{}} }},
      connect(){{}}, disconnect(){{}},
    }};
  }},
  createBuffer(ch, len, sr) {{
    return {{ length: len, sampleRate: sr, copyToChannel(){{}} }};
  }},
  createBufferSource() {{
    const n = {{ buffer: null, connect(){{}}, disconnect(){{}}, start(){{}}, stop(){{}}, onended: null }};
    nodes.push(n);
    return n;
  }},
}};
const receipts = [];
const p = new DuplexPlayout(ctx, r => receipts.push(r));
if (p.leadSamples !== 1440) throw new Error('Expected leadSamples=1440, got ' + p.leadSamples);
p.appendPcm(7, 0, new Float32Array(480));
nodes[0].onended();
const drained = receipts.filter(r => r.kind === 'playback_drained');
if (drained.length !== 1 || drained[0].event !== 7) throw new Error('Missing playback_drained: ' + JSON.stringify(receipts));
console.log('OK');
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node check failed: {proc.stderr or proc.stdout}"
    assert "OK" in proc.stdout


def test_native_actions_preserve_boundaries_and_queries(monkeypatch):
    import sys
    import torch
    from types import SimpleNamespace
    from duplex_v2.track_b_live import TrackBAudioNativeEngine, _stream_actions, parse_track_b_action_detail
    from duplex_v2.foreground_contract import track_b_history_reply

    for value in ("", " [stayed silent] ", None):
        assert track_b_history_reply(value) == "<|stay_silent|>"
    assert parse_track_b_action_detail("[stayed silent]") == ("stay_silent", "", None)
    assert list(_stream_actions(["[stayed ", "silent]"])) == [("floor_action", "stay_silent")]
    assert parse_track_b_action_detail(" There ") == ("speak", "There", None)
    assert "".join(v for k, v in _stream_actions([" There ", "are"]) if k == "text_delta") == "There are"
    pieces = ["<|de", "legate|> Give me a moment |", "| Add ", "twelve ", "to five.<|im_end|>"]
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TextIteratorStreamer=lambda *a, **k: iter(pieces)))
    from threading import Lock
    engine = object.__new__(TrackBAudioNativeEngine)
    engine._forward_lock = Lock()
    engine.device, engine.torch = torch.device("cpu"), torch
    engine.tokenizer = None
    engine.core_meta = {"eos_token_ids": [1]}
    engine.core = SimpleNamespace(generate=lambda **kw: None)
    engine.downsample_factor = 4
    engine.encode_wave_16k = lambda *a, **kw: torch.zeros(1, 2, 3)
    engine.projector = lambda x: x
    engine._assemble_prompt_embeds = lambda x, **kw: x
    events = list(engine.respond_stream_from_pcm(np.zeros(1920), sample_rate_hz=24000))
    assert events[:-1] == [("floor_action", "delegate"), ("text_delta", "Give me a moment"),
                           ("delegate_query", "Add twelve to five.")]


def test_residual_streams_each_sentence():
    import inspect
    from duplex_v2.track_b_live import Stage3ResidualCodecSpeaker
    assert inspect.signature(Stage3ResidualCodecSpeaker).parameters["max_new_tokens"].default == 384
    calls = []
    speaker = object.__new__(Stage3ResidualCodecSpeaker)
    speaker.synthesize_pcm_sync = lambda s: calls.append(s) or np.zeros(2400, np.float32)

    async def scenario():
        frames = speaker.frames("First sentence. Second sentence.")
        assert len(await anext(frames)) == 480 * 4
        assert calls == ["First sentence."]
        assert [len(p) async for p in frames] == [7680, 1920, 7680]
        assert calls == ["First sentence.", "Second sentence."]

    asyncio.run(scenario())


def test_cataphoric_setup_waits_for_payload():
    from duplex_v2.live import _is_cataphoric_setup, _DEFERRAL_BRIDGE
    for text in ("Please delegate this calculation.", "Solve the following.", "Here are the numbers.", "Work this out."):
        assert _is_cataphoric_setup(text)
    assert _DEFERRAL_BRIDGE.fullmatch("Understood. I’ll get that started for you.")
    setup = "Please delegate this calculation."
    full = setup + " Nine times four, less five."
    assert not _is_cataphoric_setup(full)
    calls = []

    class Listener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            on_partial(setup, 3840)
            async for _ in audio:
                pass
            return full

    class Fg:
        async def foreground_turn_stream(self, text, **kw):
            calls.append(text)
            yield {"delta": {"content": "Thirty one."}, "finish_reason": "stop"}

    async def scenario():
        app = application({"local": object()}, "local", listener=Listener(),
                          foreground=Fg(), model_turns=True, natural_persona=True)
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                await ws.receive()
                await ws.send_json({"kind": "mic_start"})
                for i in range(19):
                    await ws.send_bytes(_pcm_frame(0.2 if i < 3 else 0))
                    await asyncio.sleep(0.003)
                assert not calls
                await ws.send_bytes(_pcm_frame(0.2))
                await ws.send_json({"kind": "mic_end"})
                while (await ws.receive_json(timeout=3))["kind"] != "foreground_result":
                    pass
                assert calls == [full]

    asyncio.run(scenario())


def test_track_b_default_tap_gate_preserves_active_audio():
    class Worker:
        async def ask_async(self, q):
            return "A longer spoken answer."

    class Speaker:
        async def frames(self, text):
            for _ in range(10):
                yield _pcm_frame(0.1)

    class Native:
        def respond_stream_from_pcm(self, wav, **kw):
            raise AssertionError("tap should never be dispatched")

    async def scenario():
        app = application({"local": Worker()}, "local", Speaker(), track_b_engine=Native(),
                          natural_persona=True, model_turns=True,
                          listener=type("L", (), {"partial_endpoint": True})(),
                          foreground=type("F", (), {"foreground_turn_stream": lambda *a: None})())
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                assert (await ws.receive_json())["neural_vad"]
                await ws.send_json({"kind": "enable_readout"})
                await ws.receive()
                await ws.send_json({"kind": "delegate", "question": "Some speech please."})
                while (await ws.receive(timeout=3)).type != WSMsgType.BINARY:
                    pass
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1, "barge_probe": True})
                tap = np.zeros(1920, dtype="<f4")
                tap[50:58] = 0.4
                await ws.send_bytes(tap.tobytes())
                await ws.send_json({"kind": "mic_end"})
                seen = []
                while "speech_audio_complete" not in seen:
                    msg = await ws.receive(timeout=3)
                    if msg.type == WSMsgType.TEXT:
                        seen.append(msg.json()["kind"])
                assert "speech_retired" not in seen and "recognition_empty" in seen

    asyncio.run(scenario())


def test_track_b_preserves_wait_and_backchannel_special_tokens():
    from duplex_v2.track_b_live import (
        VLLMTrackBAudioNativeEngine,
        _clean_track_b_decoded_text,
        parse_track_b_action_detail,
    )

    wait_txt = _clean_track_b_decoded_text("<|wait|><|im_end|>")
    assert wait_txt == "<|wait|>"
    assert parse_track_b_action_detail(wait_txt) == ("wait", "", None)

    bc_txt = _clean_track_b_decoded_text("<|backchannel|> Mm-hm.<|im_end|>")
    assert bc_txt == "<|backchannel|> Mm-hm."
    assert parse_track_b_action_detail(bc_txt) == ("backchannel", "Mm-hm.", None)

    sil_txt = _clean_track_b_decoded_text("<|stay_silent|><|endoftext|>")
    assert parse_track_b_action_detail(sil_txt) == ("stay_silent", "", None)

    import types
    import duplex_v2.track_b_live as tbl

    captured = {}

    class _FakeTensor:
        def detach(self):
            return self

        def to(self, *a, **kw):
            return self

    class _FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch = types.SimpleNamespace(bfloat16="bf16", no_grad=lambda: _FakeNoGrad())
    orig_enc = tbl.encode_prompt_embeds_b64
    tbl.encode_prompt_embeds_b64 = lambda t: "FAKE_B64"
    try:
        class DummyEngine(VLLMTrackBAudioNativeEngine):
            def __init__(self):
                self.torch = fake_torch
                self.device = types.SimpleNamespace(type="cpu")
                self.downsample_factor = 4
                self.vllm_model = "dummy-model"
                self.encode_wave_16k = lambda wav, downsample_k=4: _FakeTensor()
                self.projector = lambda x: _FakeTensor()
                self._assemble_prompt_embeds = lambda emb, audio_history=None: emb

            def _iter_sse_deltas(self, payload):
                captured["payload"] = payload
                yield "<|wait|>"
                yield "<|im_end|>"

        eng = DummyEngine()
        events = list(eng.respond_stream_from_pcm(np.zeros(2400, dtype=np.float32), sample_rate_hz=24_000))
    finally:
        tbl.encode_prompt_embeds_b64 = orig_enc
    assert captured["payload"]["skip_special_tokens"] is False
    assert ("floor_action", "wait") in events


def test_closed_loop_track_b_residual_talker_routing_and_qwen4_s2_delegation():
    """Track B foreground uses track_b_speaker (Stage 3 v5 Residual Talker), delegates to Qwen4-FP8 S2, and Track A uses Path 1."""
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    path1_calls: list[str] = []
    residual_calls: list[str] = []
    s2_queries: list[str] = []

    class Path1Speaker:
        async def frames(self, txt: str):
            path1_calls.append(txt)
            yield struct.pack("<f", 0.08) * 480
            yield struct.pack("<f", 0.08) * 1920

    class ResidualV5Speaker:
        async def frames(self, txt: str):
            residual_calls.append(txt)
            yield struct.pack("<f", 0.14) * 480
            yield struct.pack("<f", 0.14) * 1920

    class Qwen4FP8Worker:
        async def ask_async(self, query: str) -> str:
            s2_queries.append(query)
            return "Thirty-two out of thirty-two verified."

    class DummyTrackAForeground:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), **kw):
            yield dict(delta=dict(content="Track A hybrid reply."), finish_reason="stop")

    class DummyListener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            on_partial("Hello Track A.", 1280)
            async for _ in audio:
                pass
            return "Hello Track A."

    class DummyTrackBEngine:
        turn_idx = 0

        def respond_stream_from_pcm(self, wav_pcm, **kwargs):
            self.turn_idx += 1
            if self.turn_idx == 1:
                yield ("floor_action", "speak")
                yield ("text_delta", "Your booking reference is KZ3588.")
            else:
                yield ("floor_action", "delegate")
                yield ("text_delta", "Checking that calculation now.")
                yield ("delegate_query", "Verify 32 hard cases.")
            yield ("meta", {"ear_ms": 65.5, "ttft_ms": 92.0, "total_ms": 180.0})

    async def scenario():
        app = application(
            {"Qwen4-35B-A3B-FP8": Qwen4FP8Worker()},
            "Qwen4-35B-A3B-FP8",
            Path1Speaker(),
            DummyListener(),
            foreground=DummyTrackAForeground(),
            model_turns=True,
            natural_persona=True,
            track_b_engine=DummyTrackBEngine(), neural_vad=False,  # Synthetic DC frames exercise the model-only path.
            track_b_speaker=ResidualV5Speaker(),
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = (await ws.receive()).json()
                assert ready["active_track"] == "track_b"
                assert ready["track_b_residual_talker"] is True
                assert ready["providers"] == ["Qwen4-35B-A3B-FP8"]

                await ws.send_json({"kind": "enable_readout"})
                assert (await ws.receive()).json()["kind"] == "readout_enabled"

                # Turn 1 on Track B -> must synthesize via ResidualV5Speaker, not Path1Speaker.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                await ws.receive()
                await ws.send_bytes(_pcm_frame(0.20))
                await ws.send_json({"kind": "mic_end", "capture_epoch": 1})

                got_b_pcm = got_b_complete = False
                while not (got_b_pcm and got_b_complete):
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.BINARY:
                        got_b_pcm = True
                    elif m.type == WSMsgType.TEXT and m.json().get("kind") == "speech_audio_complete":
                        got_b_complete = True
                assert residual_calls == ["Your booking reference is KZ3588."]
                assert path1_calls == []

                # Turn 2 on Track B -> <|delegate|> bridge via ResidualV5Speaker + async S2 via Qwen4-35B-A3B-FP8.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 2})
                await ws.receive()
                await ws.send_bytes(_pcm_frame(0.20))
                await ws.send_json({"kind": "mic_end", "capture_epoch": 2})

                got_bg = False
                while not got_bg:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT and m.json().get("kind") == "background_result":
                        payload = m.json()
                        assert payload["provider"] == "Qwen4-35B-A3B-FP8"
                        assert "Thirty-two out of thirty-two" in payload["text"]
                        got_bg = True
                assert s2_queries == ["Verify 32 hard cases."]
                assert "Checking that calculation now." in residual_calls

                # Switch to Track A -> must synthesize via Path1Speaker.
                await ws.send_json({"kind": "select_track", "track": "track_a"})
                while True:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT and m.json().get("kind") == "track_selected":
                        assert m.json()["track"] == "track_a"
                        break

                await ws.send_json({"kind": "mic_start", "capture_epoch": 3})
                while True:
                    m = await ws.receive(timeout=3)
                    if m.type == WSMsgType.TEXT and m.json().get("kind") == "microphone_listening":
                        break
                await ws.send_bytes(_pcm_frame(0.20))
                await ws.send_json({"kind": "mic_end", "capture_epoch": 3})

                while not any("Track A hybrid reply." in s for s in path1_calls):
                    await ws.receive(timeout=3)

    asyncio.run(scenario())


def test_stage3_v5_residual_bridge_torch_identity_and_rms_bound(tmp_path: Path):
    import pytest

    torch = pytest.importorskip("torch")
    from duplex_v2.track_b_live import build_stage3_residual_talker_bridge, load_talker_bridge_checkpoint

    bridge = build_stage3_residual_talker_bridge(2048, 512, 2048, max_ratio=0.30)
    h = torch.randn(1, 7, 2048)
    ref = torch.randn(1, 7, 2048) * 0.045
    # Zero-initialized gate and out_proj must preserve bit-exact native projection at step 0.
    assert torch.equal(bridge(h, ref), ref)

    with torch.no_grad():
        bridge.gate.fill_(5.0)
        bridge.out_proj.weight.normal_(0.0, 2.0)
    ckpt = tmp_path / "talker_bridge_v5.pt"
    torch.save(
        {
            "state_dict": bridge.state_dict(),
            "d_thinker": 2048,
            "bottleneck_dim": 512,
            "d_talker": 2048,
            "max_ratio": 0.30,
        },
        ckpt,
    )
    loaded, kind = load_talker_bridge_checkpoint(ckpt, torch.device("cpu"))
    assert kind == "residual_v5"
    cond = loaded(h, ref)
    delta_rms = (cond - ref).square().mean(dim=-1).sqrt()
    ref_rms = ref.square().mean(dim=-1).sqrt()
    assert float((delta_rms / ref_rms).max().item()) <= 0.30001


def test_qwen_speaker_retry_only_before_first_packet(tmp_path):
    import hashlib
    from contextlib import asynccontextmanager
    import aiohttp
    import pytest
    from duplex_v2.speech import QwenSpeaker

    class Session:
        calls = 0

        @asynccontextmanager
        async def post(self, *args, **kwargs):
            self.calls += 1
            yield self

        def raise_for_status(self):
            pass

        @property
        def content(self):
            return self

        async def iter_chunked(self, size):
            if self.calls <= self.failures:
                yield bytes(self.partial)
                raise self.error()
            yield bytes(960)

    async def check(error, failures, partial):
        pool = Session()
        pool.error, pool.failures, pool.partial = error, failures, partial
        ref = tmp_path / "ref"
        ref.write_bytes(b"fixture")
        speaker = QwenSpeaker("unused", ref, {"sha256": hashlib.sha256(b"fixture").hexdigest(),
                                              "transcript": "fixture"}, session=pool)
        if failures == 1 and partial < 960:
            assert [len(x) async for x in speaker.frames("hello")] == [1920]
        else:
            with pytest.raises(error):
                async for _ in speaker.frames("hello"):
                    pass
        assert pool.calls == (1 if partial >= 960 else 2)

    for error in (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError):
        for failures, partial in ((1, 0), (1, 32), (2, 0), (1, 960)):
            asyncio.run(check(error, failures, partial))


def test_w27_session_pacing_and_commit():
    from duplex_v2.live import SPEECH_EAGERNESS_PRESETS
    assert SPEECH_EAGERNESS_PRESETS == {"low": (15, 1440), "medium": (10, 1120), "high": (6, 800)}

    class Stub:
        partial_endpoint = True

        async def foreground_turn_stream(self, *args, **kwargs):
            raise AssertionError("unexpected hybrid call")

        async def frames(self, text):
            yield _pcm_frame(0.12)

        def respond_stream_from_pcm(self, wav, **kwargs):
            yield "floor_action", "speak"
            yield "text_delta", "Ready now."

    async def scenario(mode, threshold, commit):
        stub = Stub()
        traces = []
        app = application({"local": stub}, "local", stub, stub, foreground=stub,
                          model_turns=True, natural_persona=True, track_b_engine=stub,
                          neural_vad=False, audit=traces.append)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            async with client.ws_connect("/ws", origin=str(client.make_url("/")).rstrip("/")) as ws:
                ready = await ws.receive_json(timeout=3)
                assert ready["speech_eagerness"] == "medium"
                assert ready["eagerness_options"] == ["low", "medium", "high"]
                for bad in ("rapid", [], None):
                    await ws.send_json(dict(kind="set_eagerness", eagerness=bad))
                    assert (await ws.receive_json(timeout=3))["kind"] == "invalid_control"
                if mode != "medium":
                    await ws.send_json(dict(kind="set_eagerness", eagerness=mode))
                    assert await ws.receive_json(timeout=3) == dict(kind="eagerness_selected", eagerness=mode)
                await ws.send_json(dict(kind="mic_start", capture_epoch=1))
                await ws.receive_json(timeout=3)
                for level in [0.2]*3 + [0.001]*4:
                    await ws.send_bytes(_pcm_frame(level))
                for _ in range(200):
                    if any(t["kind"] == "track_b_probe_deferred_to_commit" for t in traces):
                        break
                    await asyncio.sleep(0.01)
                else:
                    raise AssertionError(traces)
                if commit:
                    await ws.send_json(dict(kind="mic_end", capture_epoch=1))
                else:
                    for _ in range(threshold - 5):
                        await ws.send_bytes(_pcm_frame(0.001))
                    # Acknowledgement fences all preceding frames on this socket.
                    await ws.send_json(dict(kind="set_eagerness", eagerness=mode))
                    while (event := await ws.receive_json(timeout=3))["kind"] != "eagerness_selected":
                        assert event["kind"] == "microphone_listening"
                    await ws.send_bytes(_pcm_frame(0.001))
                while True:
                    event = await ws.receive_json(timeout=3)
                    if event["kind"] == "foreground_result":
                        assert event["text"] == "Ready now."
                        break
                    assert not commit or event["kind"] != "microphone_endpoint"

    for mode, threshold in (("high", 6), ("medium", 10), ("low", 15)):
        for commit in (True, False):
            asyncio.run(scenario(mode, threshold, commit))
