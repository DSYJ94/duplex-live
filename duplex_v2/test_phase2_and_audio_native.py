import asyncio
from hashlib import sha256
import json
import math
import struct
import wave

import aiohttp
from aiohttp import web
import numpy as np
import pytest


def _sine_frame(freq_hz: float, *, amp: float = 0.2, phase: float = 0.0) -> bytes:
    t = np.arange(1920, dtype=np.float32) / 24_000.0
    samples = (amp * np.sin(2.0 * math.pi * freq_hz * t + phase)).astype("<f4")
    return samples.tobytes()


def test_causal_prosody_tracker_detects_pitch_slope_energy_drop_and_silence():
    from duplex_v2.prosody import ProsodyTracker

    rising = ProsodyTracker()
    for freq in (140.0, 165.0, 195.0, 230.0):
        summary = rising.observe(_sine_frame(freq, amp=0.25))
    assert summary.pitch == "rising"
    assert summary.voiced_ms == 320
    assert "[prosody pitch=rising" in rising.format_tag()

    falling = ProsodyTracker()
    for freq, amp in ((230.0, 0.30), (195.0, 0.25), (165.0, 0.20), (140.0, 0.12)):
        summary = falling.observe(_sine_frame(freq, amp=amp))
    assert summary.pitch == "falling"
    assert summary.energy == "dropping"

    quiet = ProsodyTracker()
    silence = np.zeros(1920, dtype="<f4").tobytes()
    s = quiet.observe(silence)
    assert s.pitch == "unvoiced"
    assert s.energy == "quiet"
    assert quiet.format_tag() == "[prosody pitch=unvoiced energy=quiet voiced_ms=0]"


def test_partial_endpoint_and_foreground_contract_preserve_default_hash():
    from duplex_v2.foreground_contract import request_sha256, scoped_tool_arguments, turn_request
    from duplex_v2.speech import PartialTurnEndpoint

    baseline = turn_request("What is seven times six?", pause_ms=240)
    with_prosody = turn_request(
        "What is seven times six?",
        pause_ms=240,
        prosody="[prosody pitch=rising energy=steady voiced_ms=320]",
    )
    assert request_sha256(baseline) != request_sha256(with_prosody)
    assert "[prosody pitch=rising" in with_prosody["messages"][-1]["content"]

    ep = PartialTurnEndpoint(model_driven=True, track_prosody=True)
    ep.observe(_sine_frame(160.0))
    ep.observe(_sine_frame(210.0))
    assert ep.prosody_tag().startswith("[prosody pitch=")

    micro = turn_request("What is 17 * 23?", pause_ms=240, s1_micro_tools=True)
    tool_names = {t["function"]["name"] for t in micro["tools"]}
    assert {"calculate_integer", "solve_congruences"} <= tool_names
    assert scoped_tool_arguments(micro, "calculate_integer", '{"expression":"17 * 23"}') == {
        "expression": "17 * 23"
    }
    assert scoped_tool_arguments(
        micro, "solve_congruences", '{"remainders":[2,3],"divisors":[3,5]}'
    ) == {"remainders": [2, 3], "divisors": [3, 5]}
    with pytest.raises(ValueError):
        scoped_tool_arguments(micro, "solve_congruences", '{"remainders":[2],"divisors":[3,5]}')


def test_delegation_net_utility_and_paired_grpo_advantages():
    from duplex_v2.delegation_utility import (
        RoutingOutcome,
        delegation_net_utility,
        paired_routing_advantages,
        parse_shadow_followup,
    )

    good_s1 = RoutingOutcome(action="direct_s1", answer_quality=0.95, wait_seconds=0.25, needed_s2=False)
    bad_s1 = RoutingOutcome(action="direct_s1", answer_quality=0.35, wait_seconds=0.25, needed_s2=True)
    justified_s2 = RoutingOutcome(action="delegate_s2", answer_quality=0.95, wait_seconds=2.0, needed_s2=True)
    wasted_s2 = RoutingOutcome(action="delegate_s2", answer_quality=0.95, wait_seconds=2.5, needed_s2=False)

    assert delegation_net_utility(good_s1) > delegation_net_utility(wasted_s2)
    assert delegation_net_utility(justified_s2) > delegation_net_utility(bad_s1)

    rows = paired_routing_advantages(
        {
            ("scene-1", "a" * 64): [(0, bad_s1), (1, justified_s2)],
            ("scene-2", "b" * 64): [(0, good_s1), (1, wasted_s2)],
        }
    )
    assert len(rows) == 4
    s1_adv = [r["advantage"] for r in rows if r["scene_id"] == "scene-1"]
    assert pytest.approx(sum(s1_adv), abs=1e-6) == 0.0
    assert s1_adv[1] > s1_adv[0]

    assert parse_shadow_followup("NO_ADDITION") is None
    assert parse_shadow_followup("no_addition.") is None
    assert parse_shadow_followup("Note that the exemption only applies after April.") == (
        "Note that the exemption only applies after April."
    )
    assert parse_shadow_followup("<|wait|> ignore") is None


def test_voice_bank_validation_and_live_voice_switching(tmp_path):
    from duplex_v2.live import application
    from duplex_v2.voice_bank import VoiceBank, VoiceSpeakerRouter

    wav_a = tmp_path / "alice.wav"
    wav_b = tmp_path / "bob.wav"
    wav_a.write_bytes(b"RIFFalice")
    wav_b.write_bytes(b"RIFFbob")
    perm = sha256(b"signed-consent").hexdigest()

    manifest = tmp_path / "voices.json"
    manifest.write_text(
        json.dumps(
            {
                "default_voice": "alice",
                "voices": [
                    {
                        "voice_id": "alice",
                        "display_name": "Alice (UK)",
                        "reference_path": "alice.wav",
                        "sha256": sha256(wav_a.read_bytes()).hexdigest(),
                        "permission_sha256": perm,
                    },
                    {
                        "voice_id": "bob",
                        "display_name": "Bob (UK)",
                        "reference_path": "bob.wav",
                        "sha256": sha256(wav_b.read_bytes()).hexdigest(),
                        "permission_sha256": perm,
                    },
                ],
            }
        )
    )
    bank = VoiceBank.from_manifest(manifest)
    assert [e.voice_id for e in bank.entries] == ["alice", "bob"]

    wav_b.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        VoiceBank.from_manifest(manifest)

    class TagSpeaker:
        def __init__(self, marker):
            self.marker = marker

        async def frames(self, _text):
            yield struct.pack("<f", self.marker) * 480

    router = VoiceSpeakerRouter({"alice": TagSpeaker(0.125), "bob": TagSpeaker(0.375)}, "alice")

    class SimpleFG:
        def ask_stream(self, _q):
            yield "Hello there."

    async def exercise():
        runner = web.AppRunner(
            application({"qwen": SimpleFG()}, "qwen", voice_bank=router),
            access_log=None,
        )
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    f"http://127.0.0.1:{port}/ws",
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                ) as ws:
                    ready = await ws.receive_json()
                    assert ready["voices"] == ["alice", "bob"]
                    assert ready["active_voice"] == "alice"

                    await ws.send_json({"kind": "select_voice", "voice": "bob"})
                    switched = await ws.receive_json()
                    assert switched == {"kind": "voice_selected", "voice": "bob"}

                    await ws.send_json({"kind": "select_voice", "voice": "unknown"})
                    invalid = await ws.receive_json()
                    assert invalid == {"kind": "invalid_control"}
        finally:
            await runner.cleanup()

    asyncio.run(exercise())


def test_live_s1_micro_tool_and_shadow_s2_with_barge_in():
    from duplex_v2.live import application
    from duplex_v2.speech import NemotronListener

    class ScriptedListener(NemotronListener):
        def __init__(self):
            super().__init__("http://127.0.0.1/recognize", "ws://127.0.0.1/recognition")
            self.calls = 0

        async def recognize_with_partials(self, frames, on_partial):
            self.calls += 1
            text = "What is 17 times 23?" if self.calls == 1 else "Tell me about photosynthesis."
            async for _ in frames:
                on_partial(text, 1280)
            return text

    class ScriptedForeground:
        async def foreground_turn_stream(self, text, **kwargs):
            if "17 times 23" in text:
                assert kwargs.get("s1_micro_tools") is True
                yield {"delta": {"content": "Let me calculate that. "}, "finish_reason": None}
                yield {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "calculate_integer", "arguments": '{"expression":"17*23"}'}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            else:
                yield {"delta": {"content": "Plants convert light into chemical energy."}, "finish_reason": "stop"}

    class ScriptedS2:
        def __init__(self, reply: str, delay: float = 0.0):
            self.reply = reply
            self.delay = delay
            self.calls = 0

        async def ask_async(self, _prompt):
            self.calls += 1
            if self.delay:
                await asyncio.sleep(self.delay)
            return self.reply

    async def recv_until(ws, target_kinds):
        collected = {}
        while not target_kinds <= collected.keys():
            msg = await asyncio.wait_for(ws.receive_json(), timeout=3.0)
            collected[msg["kind"]] = msg
        return collected

    async def exercise():
        listener = ScriptedListener()
        s2 = ScriptedS2("More precisely, chlorophyll absorbs red and blue wavelengths in chloroplasts.")
        runner = web.AppRunner(
            application(
                {"gemini": s2},
                "gemini",
                listener=listener,
                foreground=ScriptedForeground(),
                model_turns=True,
                s1_micro_tools=True,
                shadow_s2=True,
            ),
            access_log=None,
        )
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        quiet = np.zeros(1920, dtype="<f4").tobytes()
        voiced = _sine_frame(180.0, amp=0.25)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    f"http://127.0.0.1:{port}/ws",
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                ) as ws:
                    ready = await ws.receive_json()
                    assert ready["s1_micro_tools"] is True
                    assert ready["shadow_s2"] is True

                    # Turn 1: S1 resolves 17*23 synchronously via micro-tool without S2 calls.
                    await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                    await recv_until(ws, {"microphone_listening"})
                    await ws.send_bytes(voiced)
                    await ws.send_bytes(quiet)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                    kinds = await recv_until(ws, {"foreground_result"})
                    assert kinds["foreground_result"]["text"] == "The answer is 391."
                    assert kinds["foreground_result"]["micro_tool"] == "calculate_integer"
                    assert s2.calls == 0

                    # Turn 2: S1 answers directly, and Shadow S2 follows up with shadow_deepen.
                    await ws.send_json({"kind": "mic_start", "capture_epoch": 2})
                    await recv_until(ws, {"microphone_listening"})
                    await ws.send_bytes(voiced)
                    await ws.send_bytes(quiet)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                    kinds = await recv_until(ws, {"foreground_result", "shadow_deepen"})
                    assert "chlorophyll" in kinds["shadow_deepen"]["text"]
                    assert s2.calls == 1

                    # Turn 3: Barge-in (mic_start) cancels pending delayed shadow S2 with zero stale shadow_deepen.
                    s2.delay = 0.4
                    await ws.send_json({"kind": "mic_start", "capture_epoch": 3})
                    await recv_until(ws, {"microphone_listening"})
                    await ws.send_bytes(voiced)
                    await ws.send_bytes(quiet)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": 3})
                    await recv_until(ws, {"foreground_result"})
                    await ws.send_json({"kind": "mic_start", "capture_epoch": 4})
                    barge = await recv_until(ws, {"microphone_listening"})
                    assert "shadow_deepen" not in barge
        finally:
            await runner.cleanup()

    asyncio.run(exercise())


def test_audio_native_catalog_projector_freeze_and_dual_talkers():
    from duplex_v2.audio_native import (
        AudioProjectorNumpy,
        NeuralTalkerConfig,
        ProjectorConfig,
        TalkerChunk,
        build_talker,
        projector_binding_receipt,
        thinkers_by_tier,
        verify_freeze_invariants,
    )

    small_ids = {s.thinker_id for s in thinkers_by_tier("small")}
    large_ids = {s.thinker_id for s in thinkers_by_tier("large")}
    assert "qwen3.6-35b-a3b" in small_ids
    assert "qwen3.5-122b-a10b" in large_ids
    assert "gpt-oss-120b" in large_ids

    cfg_small = ProjectorConfig("qwen-aut-streaming", "qwen3.6-35b-a3b", downsample_factor=4)
    cfg_large = ProjectorConfig("qwen-aut-streaming", "qwen3.5-122b-a10b", downsample_factor=4)
    rcpt_small = projector_binding_receipt(cfg_small)
    rcpt_large = projector_binding_receipt(cfg_large)
    assert rcpt_small["encoder_portable"] is True
    assert rcpt_small["projector_portable"] is False
    assert rcpt_small["binding_sha256"] != rcpt_large["binding_sha256"]

    proj_small = AudioProjectorNumpy(cfg_small)
    proj_large = AudioProjectorNumpy(cfg_large)
    feats = np.ones((2, 12, 1280), dtype=np.float32) * 0.1
    assert proj_small.forward(feats).shape == (2, 3, 2048)
    assert proj_large.forward(feats).shape == (2, 3, 3072)

    # Streaming causal chunking matches batch shape.
    out_a = proj_small.project_chunk(feats[:, :2, :])
    out_b = proj_small.project_chunk(feats[:, 2:8, :])
    assert out_a.shape == (2, 0, 2048)
    assert out_b.shape == (2, 2, 2048)

    # Stage 1 & Stage 2 freeze invariants.
    assert verify_freeze_invariants(
        [("audio_encoder.conv.weight", False), ("audio_projector.w1", True), ("model.layers.0.mlp.experts.up", False)],
        stage=1,
    )["trainable_count"] == 1
    with pytest.raises(ValueError, match="violated"):
        verify_freeze_invariants([("audio_encoder.conv.weight", True), ("audio_projector.w1", True)], stage=1)
    with pytest.raises(ValueError, match="violated"):
        verify_freeze_invariants([("model.layers.0.mlp.experts.down", True)], stage=2)
    assert verify_freeze_invariants(
        [
            ("audio_encoder.conv.weight", False),
            ("audio_projector.w1", True),
            ("model.layers.0.self_attn.q_proj.lora_A.weight", True),
            ("neural_talker.proj.weight", True),
        ],
        stage=2,
    )["trainable_count"] == 3

    # Dual Talker toggle on the same ThinkerChunk stream.
    class MockSpeaker:
        async def frames(self, text):
            assert text
            yield np.zeros(480, dtype="<f4").tobytes()

    async def chunk_stream(hidden_dim: int, spk_emb: np.ndarray):
        yield TalkerChunk(
            text_delta="Hello world.",
            hidden_state=np.ones((2, hidden_dim), dtype=np.float32) * 0.2,
            voice_embedding=spk_emb,
            is_final=True,
        )

    async def run_both():
        spk1 = np.ones((256,), dtype=np.float32) * 0.1
        spk2 = np.ones((256,), dtype=np.float32) * -0.4

        t1 = build_talker("qwen3-tts", speaker=MockSpeaker())
        pcm1 = [p async for p in t1.stream_pcm(chunk_stream(2048, spk1))]
        assert len(pcm1) == 1 and len(pcm1[0]) == 480 * 4

        t2 = build_talker("neural-talker", config=NeuralTalkerConfig(d_model=2048))
        pcm2 = [p async for p in t2.stream_pcm(chunk_stream(2048, spk1))]
        assert len(pcm2) == 2 and all(len(p) == 1920 * 4 for p in pcm2)

        h = np.ones((2, 2048), dtype=np.float32) * 0.2
        assert not np.array_equal(t2.predict_codebooks(h, spk1), t2.predict_codebooks(h, spk2))

    asyncio.run(run_both())


def test_ultravox_swiglu_projector_sov_omni_catalog_and_audio_complexity_router():
    from duplex_v2.audio_native import (
        AudioProjectorNumpy,
        ENCODER_CATALOG,
        ProjectorConfig,
        THINKER_CATALOG,
        projector_parameter_count,
        verify_freeze_invariants,
    )
    from duplex_v2.delegation_utility import AudioComplexityRouterHead, expects_spelling

    assert "whisper-large-v3-turbo" in ENCODER_CATALOG
    assert THINKER_CATALOG["sov-omni-1-mini"].d_model == 5376

    cfg_sov = ProjectorConfig(
        "whisper-large-v3-turbo",
        "sov-omni-1-mini",
        downsample_factor=8,
        hidden_dim=4096,
        projector_act="swiglu",
    )
    assert projector_parameter_count(cfg_sov) == 10240 * 4096 + 2048 * 5376 + 10240 + 2048
    feats = np.ones((2, 16, 1280), dtype=np.float32) * 0.05
    assert AudioProjectorNumpy(cfg_sov).forward(feats).shape == (2, 2, 5376)

    cfg_qwen_uv = ProjectorConfig(
        "whisper-large-v3-turbo",
        "qwen3.6-35b-a3b",
        downsample_factor=8,
        hidden_dim=4096,
        projector_act="swiglu",
    )
    assert AudioProjectorNumpy(cfg_qwen_uv).forward(feats).shape == (2, 2, 2048)

    assert verify_freeze_invariants(
        [
            ("audio_encoder.conv1.weight", False),
            ("audio_encoder.layers.0.self_attn.q_proj.lora_A.weight", True),
            ("audio_projector.linear_1.weight", True),
            ("model.layers.0.mlp.experts.down", False),
        ],
        stage=1,
        allow_encoder_lora=True,
    )["trainable_count"] == 2
    with pytest.raises(ValueError, match="violated"):
        verify_freeze_invariants(
            [("audio_encoder.conv1.weight", True), ("audio_projector.linear_1.weight", True)],
            stage=1,
            allow_encoder_lora=True,
        )

    w = np.zeros((768,), dtype=np.float32)
    w[0] = 3.0
    router = AudioComplexityRouterHead(w, bias=-0.5, threshold=0.5129)
    hard_emb = np.zeros((768,), dtype=np.float32)
    hard_emb[0] = 2.0
    easy_emb = np.zeros((768,), dtype=np.float32)
    easy_emb[0] = -2.0
    assert router.should_trigger_shadow_s2(hard_emb) is True
    assert router.should_trigger_shadow_s2(easy_emb) is False

    assert expects_spelling("Could you spell your email address letter by letter?") is True
    assert expects_spelling("What is the inspection code for Birch Harbour?") is True
    assert expects_spelling("Sure, let me explain how photosynthesis works.") is False
