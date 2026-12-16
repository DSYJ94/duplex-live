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


def test_late_playback_desk_tap_rejected_and_real_barge_cuts_both_tracks():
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

    async def run_case(track: str):
        tb = TrackBEngine() if track == "track_b" else None
        app = application(
            {"local": Worker()}, "local", Speaker(), TrackAEmptyListener(),
            foreground=Fg(), model_turns=True, natural_persona=True,
            track_b_engine=tb,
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
                            await ws.send_bytes(_pcm_frame(0.25))
                            await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                        if k == "foreground_result":
                            break
                assert "speech_retired" in events2, f"{track}: missed real barge-in cutoff: {events2}"

                # Explicit playback_drained control validates cleanly.
                await ws.send_json({"kind": "playback_drained", "speech_id": 1})

    asyncio.run(run_case("track_a"))
    asyncio.run(run_case("track_b"))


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
            foreground=Fg(), model_turns=True, natural_persona=True, track_b_engine=tb,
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

                # Phrase 2: user resumes speaking + 4 quiet frames -> native speak auto-releases capture!
                for _ in range(3):
                    await ws.send_bytes(_pcm_frame(0.20))
                for _ in range(4):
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
                assert tb.probe_count == 2

    asyncio.run(run_scenario())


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

