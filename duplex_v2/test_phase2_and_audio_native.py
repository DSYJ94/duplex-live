import asyncio
from hashlib import sha256
import json
import math
from pathlib import Path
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


def test_phase2_dataset_compiler_and_track_b_stage1_dry_run(tmp_path):
    import json
    import wave

    from duplex_v2.phase2_dataset import SAMPLE_RATE_HZ, compile_phase2_dataset
    from duplex_v2.track_b_train import TrackBStage1Config, mix_room_echo, run_stage1_projector_training

    pilot_dir = tmp_path / "pilot"
    for sub in ("receipts", "ch0_user", "ch1_assistant"):
        (pilot_dir / sub).mkdir(parents=True)

    ep_id = "unit-ep-01"
    samples = SAMPLE_RATE_HZ * 4
    t = np.arange(samples, dtype=np.float32) / SAMPLE_RATE_HZ
    user_wave = (0.2 * np.sin(2 * np.pi * 180.0 * t) * 32767.0).astype("<i2")
    asst_wave = (0.15 * np.sin(2 * np.pi * 240.0 * t) * 32767.0).astype("<i2")

    for folder, data in (("ch0_user", user_wave), ("ch1_assistant", asst_wave)):
        with wave.open(str(pilot_dir / folder / f"{ep_id}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE_HZ)
            wf.writeframes(data.tobytes())

    text = "So I wanted to check the train times... um, wait a moment. Sure, take your time."
    receipt = {
        "schema": "duplex-simba-duet-episode-v1",
        "provenance_class": "closed-content",
        "episode_id": ep_id,
        "regime": "hesitation_vs_end",
        "text": text,
        "segments": [
            {"turn_index": 0, "speaker": "user", "channel": 0, "overlay": False,
             "start": 0, "end": 57, "start_time": 100, "end_time": 2400},
            {"turn_index": 1, "speaker": "assistant", "channel": 1, "overlay": False,
             "start": 58, "end": len(text), "start_time": 2720, "end_time": 3800},
        ],
    }
    (pilot_dir / "receipts" / f"{ep_id}.json").write_text(json.dumps(receipt), encoding="utf-8")

    out_dir = tmp_path / "compiled"
    manifest = compile_phase2_dataset(pilot_dir, out_dir)
    assert manifest["provenance_class"] == "closed-content"
    assert manifest["episode_count"] == 1
    assert manifest["track_a_examples"] >= 2  # mid_turn_wait + turn_response
    assert manifest["track_b_examples"] == 1

    stage1_receipt = run_stage1_projector_training(
        TrackBStage1Config(steps=2),
        out_dir=tmp_path / "stage1",
        dry_run_synthetic=True,
    )
    assert stage1_receipt["projected_shape"] == [1, 2, 2048]
    assert stage1_receipt["freeze_invariants"]["trainable_count"] == 3

    mixed = mix_room_echo(np.zeros(2400, dtype=np.float32), np.ones(2400, dtype=np.float32), gain=0.2, delay_ms=20)
    assert float(np.max(np.abs(mixed))) == pytest.approx(0.2, abs=1e-5)

    receipt["provenance_class"] = "open-web"
    (pilot_dir / "receipts" / f"{ep_id}.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="closed-content"):
        compile_phase2_dataset(pilot_dir, tmp_path / "compiled_bad")


def test_phase2_sft_epoch_bridge_log_mel_and_stage1_launchers(tmp_path):
    import json
    from pathlib import Path
    import wave

    from duplex_v2.foreground_contract import BACKCHANNEL, WAIT
    from duplex_v2.phase2_dataset import SAMPLE_RATE_HZ, compile_phase2_dataset, compile_phase2_sft_epoch
    from duplex_v2.sft_train import epoch_inputs
    from duplex_v2.track_b_train import (
        TrackBStage1Config,
        extract_log_mel_frames,
        render_stage1_gcp_command,
        render_stage1_slurm_script,
    )

    # Create two sealed mini-batches and verify merging + duplicate ID protection.
    def write_ep(batch_dir: Path, ep_id: str, regime: str):
        for sub in ("receipts", "ch0_user", "ch1_assistant"):
            (batch_dir / sub).mkdir(parents=True, exist_ok=True)
        samples = SAMPLE_RATE_HZ * 3
        pcm = (0.15 * np.sin(2 * np.pi * 220.0 * np.arange(samples) / SAMPLE_RATE_HZ) * 32767.0).astype("<i2")
        for folder in ("ch0_user", "ch1_assistant"):
            with wave.open(str(batch_dir / folder / f"{ep_id}.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE_HZ)
                wf.writeframes(pcm.tobytes())
        text = "What is the postcode for Oxford? It is O X one, two J D."
        receipt = {
            "schema": "duplex-simba-duet-episode-v1",
            "provenance_class": "closed-content",
            "episode_id": ep_id,
            "regime": regime,
            "text": text,
            "segments": [
                {"turn_index": 0, "speaker": "user", "channel": 0, "overlay": False,
                 "start": 0, "end": 32, "start_time": 100, "end_time": 1800},
                {"turn_index": 1, "speaker": "assistant", "channel": 1, "overlay": False,
                 "start": 33, "end": len(text), "start_time": 2120, "end_time": 2900},
            ],
        }
        (batch_dir / "receipts" / f"{ep_id}.json").write_text(json.dumps(receipt), encoding="utf-8")

    b1, b2 = tmp_path / "b1", tmp_path / "b2"
    write_ep(b1, "ep-a", "hesitation_vs_end")
    write_ep(b2, "ep-b", "spelled_identifiers")

    merged_dir = tmp_path / "merged"
    manifest = compile_phase2_dataset([b1, b2], merged_dir)
    assert manifest["episode_count"] == 2
    assert len(manifest["source_dirs"]) == 2

    with pytest.raises(ValueError, match="Duplicate episode_id"):
        compile_phase2_dataset([b1, b1], tmp_path / "dup")

    class StubTokenizer:
        def encode(self, text, add_special_tokens=False):
            if text == WAIT:
                return [9001]
            if text == BACKCHANNEL:
                return [9002]
            tokens = []
            i = 0
            while i < len(text):
                if text.startswith(WAIT, i):
                    tokens.append(9001)
                    i += len(WAIT)
                elif text.startswith(BACKCHANNEL, i):
                    tokens.append(9002)
                    i += len(BACKCHANNEL)
                else:
                    tokens.append(100 + (ord(text[i]) % 200))
                    i += 1
            return tokens

        def convert_ids_to_tokens(self, tid):
            if tid == 9001:
                return WAIT
            if tid == 9002:
                return BACKCHANNEL
            return f"tok_{tid}"

        def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    sft_out = tmp_path / "sft_epoch"
    model_pin = ("Qwen/Qwen3.6-35B-A3B", "rev-test")
    epoch_meta = compile_phase2_sft_epoch(
        Path(manifest["track_a_path"]),
        StubTokenizer(),
        sft_out,
        model_pin=model_pin,
        world_size=2,
        examples_per_microbatch=1,
        microbatches_per_update=1,
    )
    assert epoch_meta["archive"]["examples"] == manifest["track_a_examples"]
    by_id, updates, weights = epoch_inputs(Path(epoch_meta["archive_dir"]), Path(epoch_meta["plan_dir"]), 2, model_pin)
    assert len(by_id) == manifest["track_a_examples"]
    assert len(updates) >= 1
    assert set(weights) == {"hesitation_vs_end", "spelled_identifiers"}

    # Log-mel extractor + cluster launcher rendering.
    mel = extract_log_mel_frames(np.zeros(SAMPLE_RATE_HZ // 2, dtype=np.float32))
    assert mel.ndim == 2 and mel.shape[1] == 80 and mel.dtype == np.float32

    cfg = TrackBStage1Config(steps=100, batch_size=8)
    slurm = render_stage1_slurm_script(
        cfg,
        manifest_path=merged_dir / "manifest.json",
        encoder_path=Path("/models/whisper"),
        thinker_path=Path("/models/qwen"),
        out_dir=tmp_path / "tb_out",
        image_path=Path("/images/omni.sif"),
    )
    assert "#SBATCH --gpus=1" in slurm and "duplex_v2.track_b_train" in slurm
    gcp_cmd = render_stage1_gcp_command(cfg, manifest_path=merged_dir / "manifest.json", out_dir=tmp_path / "tb_out")
    assert "gcloud compute ssh" in gcp_cmd and "duplex_v2.track_b_train" in gcp_cmd


def test_torch_stage1_loop_if_torch_available(tmp_path):
    torch = pytest.importorskip("torch")
    from duplex_v2.track_b_train import TrackBStage1Config, run_torch_stage1_loop

    cfg = TrackBStage1Config(steps=4, batch_size=2, warmup_steps=1, learning_rate=1e-4)
    records = [{"episode_id": f"ep-{i}"} for i in range(4)]

    def enc_fn(batch):
        return torch.ones((len(batch), 16, 1280), dtype=torch.float32) * 0.2

    def tgt_fn(batch, projected_len):
        return torch.ones((len(batch), projected_len, 2048), dtype=torch.float32) * 0.1

    receipt = run_torch_stage1_loop(
        cfg,
        records,
        out_dir=tmp_path / "torch_s1",
        encoder_fn=enc_fn,
        thinker_target_fn=tgt_fn,
    )
    assert receipt["steps_completed"] == 4
    assert receipt["final_loss"] < receipt["initial_loss"]
    assert Path(receipt["projector_checkpoint"]).is_file()


def test_non_speech_impulses_and_gpt_live_synth_dry_run(tmp_path):
    import json
    from duplex_v2.gpt_live_synth import (
        build_default_specs,
        create_gpt_live_session,
        render_elevenlabs_turns,
    )
    from duplex_v2.track_b_train import mix_non_speech_impulses

    clean = np.zeros(24000, dtype=np.float32)
    noisy = mix_non_speech_impulses(clean, seed=7, num_impulses=4)
    assert noisy.shape == clean.shape and noisy.dtype == np.float32
    assert 0.05 < float(np.max(np.abs(noisy))) <= 1.0

    specs = build_default_specs()
    assert len(specs) == 2 and specs[0].regime == "conditional_silence_and_wake_cue"
    manifest = render_elevenlabs_turns(specs, tmp_path / "gl_el", dry_run=True)
    assert manifest["provenance_class"] == "closed-content"
    assert manifest["episodes"] == 2

    class FakeResp:
        def read(self):
            return json.dumps({"id": "sess_abc", "client_secret": {"value": "ek_secret_do_not_persist"}}).encode()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    receipt = create_gpt_live_session(specs[0], "sk-fake", opener=lambda req, timeout=20.0: FakeResp())
    assert receipt["provenance_class"] == "closed-content"
    assert receipt["session_id"] == "sess_abc"
    assert "ek_secret" not in json.dumps(receipt)


def test_stay_silent_tool_supervision_and_replay_mix(tmp_path):
    import json
    from pathlib import Path
    from duplex_v2.foreground_contract import BACKCHANNEL, WAIT
    from duplex_v2.phase2_dataset import compile_phase2_sft_epoch
    from duplex_v2.sft_data import compile_foreground_turn
    from duplex_v2.sft_train import epoch_inputs, validate_training_admission

    class StubTok:
        def encode(self, text, add_special_tokens=False):
            if text == WAIT:
                return [248077]
            if text == BACKCHANNEL:
                return [248078]
            return [100 + (ord(c) % 200) for c in text] or [100]

        def convert_ids_to_tokens(self, tid):
            if tid == 248077:
                return WAIT
            if tid == 248078:
                return BACKCHANNEL
            return f"t{tid}"

        def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
            parts = []
            for m in messages:
                calls = m.get("tool_calls") or ()
                call_txt = json.dumps(calls) if calls else ""
                parts.append(f"<{m['role']}>{m.get('content', '')}{call_txt}</{m['role']}>")
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    tok = StubTok()
    compiled_ss = compile_foreground_turn(
        tok,
        text="Stay silent until I say Geronimo.",
        pause_ms=960,
        target={"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "stay_silent", "arguments": {"reason": "waiting for cue"}}}
        ]},
        natural_persona=True,
    )
    assert len(compiled_ss["assistant_positions"]) > 0

    track_a = tmp_path / "track_a.jsonl"
    track_a.write_text(json.dumps({
        "episode_id": "ep-wake-1",
        "regime": "conditional_silence_and_wake_cue",
        "provenance_class": "closed-content",
        "text": "Stay silent until I say Geronimo.",
        "pause_ms": 960,
        "history": [],
        "state": "idle",
        "pending": None,
        "prosody_tag": None,
        "natural_persona": True,
        "target": "[stayed silent]",
        "target_tool_calls": [
            {"type": "function", "function": {"name": "stay_silent", "arguments": {"reason": "waiting for cue"}}}
        ],
    }) + "\n", encoding="utf-8")

    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    (mix_dir / "examples.jsonl").write_text(
        json.dumps({"id": "gc-1", "group": "pause", "pool": "curriculum", "input_ids": [1, 2, 3], "assistant_positions": [2]}) + "\n"
        + json.dumps({"id": "rep-1", "group": "oasst1", "pool": "replay", "input_ids": [1, 2, 3, 4], "assistant_positions": [3]}) + "\n",
        encoding="utf-8",
    )
    (mix_dir / "summary.json").write_text(json.dumps({"category_loss_weight": {"pause": 2.33}}), encoding="utf-8")

    pin = ("Qwen/Qwen3.6-35B-A3B", "rev-test")
    meta = compile_phase2_sft_epoch(
        track_a,
        tok,
        tmp_path / "epoch_v3",
        model_pin=pin,
        world_size=2,
        examples_per_microbatch=1,
        microbatches_per_update=1,
        mix_replay_archive=mix_dir,
        phase2_repeat=2,
        max_gate_c_examples=10,
        max_replay_examples=10,
    )
    validate_training_admission(Path(meta["archive_dir"]), Path(meta["archive_dir"]) / "admission.json", pin)
    by_id, updates, weights = epoch_inputs(Path(meta["archive_dir"]), Path(meta["plan_dir"]), 2, pin)
    assert len(by_id) == 4  # 2x phase2 + 1 gate_c + 1 replay
    assert weights["pause"] == 2.33


def test_elevenlabs_wav_render_and_gpt_live_ws_recorder(tmp_path, monkeypatch):
    import asyncio
    import base64
    import json
    import struct
    import wave
    import pytest
    from duplex_v2.gpt_live_synth import (
        build_default_specs,
        build_elevenlabs_batch_specs,
        load_openai_api_key,
        record_gpt_live_pilot,
        render_elevenlabs_turns,
    )

    batch_specs = build_elevenlabs_batch_specs()
    assert len(batch_specs) == 24
    total_chars = sum(len(t["text"]) for s in batch_specs for t in s.turns if t["text"] != "[stayed silent]")
    assert total_chars <= 15_000

    with pytest.raises(ValueError, match="exceeds max_chars"):
        render_elevenlabs_turns(batch_specs, tmp_path / "too_big", dry_run=True, max_chars=100)

    seen_voices = []

    def fake_pcm(text, voice_id, key):
        seen_voices.append(voice_id)
        return struct.pack("<480h", *([400] * 480))

    el_dir = tmp_path / "el_live"
    manifest = render_elevenlabs_turns(
        build_default_specs(),
        el_dir,
        voice="charlotte",
        user_voices=["uvoice_a", "uvoice_b"],
        api_key="el-test-key",
        fetch_pcm=fake_pcm,
    )
    assert manifest["provenance_class"] == "closed-content"
    assert manifest["rendered_turns"] == 6
    assert "uvoice_a" in seen_voices and "uvoice_b" in seen_voices
    turn0_wav = el_dir / "ch_turns" / "gptlive-001-wake-geronimo_turn00_user.wav"
    assert turn0_wav.is_file()
    with wave.open(str(turn0_wav), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import duplex_v2.live_heldout as lh
    monkeypatch.setattr(lh, "load_key", lambda env, svc: "sk-kc-test" if svc == "duplex-gpt-live" else "")
    assert load_openai_api_key() == "sk-kc-test"

    class FakeWS:
        def __init__(self, endpoint, **kwargs):
            self._incoming = asyncio.Queue()
            self._turn_idx = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def send(self, raw):
            msg = json.loads(raw)
            kind = msg["type"]
            if kind == "session.start":
                await self._incoming.put(json.dumps({
                    "type": "session.started",
                    "session": {"id": "sess_live_1", "model": "gpt-live-1.1"},
                }))
            elif kind == "session.input_audio.append":
                pcm = base64.b64decode(msg["audio"])
                # Emit audio only after the 3rd user turn (wake cue Geronimo)
                if any(pcm) and self._turn_idx < 3:
                    self._turn_idx += 1
                    if self._turn_idx == 3:
                        await self._incoming.put(json.dumps({
                            "type": "session.output_audio.delta",
                            "delta": base64.b64encode(struct.pack("<480h", *([600] * 480))).decode(),
                        }))
                        await self._incoming.put(json.dumps({
                            "type": "session.output_transcript.delta",
                            "delta": "One hundred.",
                        }))
            elif kind == "session.close":
                await self._incoming.put(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self._incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    gl_dir = tmp_path / "gpt_live"
    summary = asyncio.run(
        record_gpt_live_pilot(
            build_default_specs(),
            el_dir,
            gl_dir,
            api_key="sk-fake",
            max_episodes=1,
            max_spend_usd=5.0,
            connect_fn=lambda ep, **kw: FakeWS(ep, **kw),
            realtime_pacing=False,
        )
    )
    assert summary["episodes_recorded"] == 1
    assert summary["conditional_silence_passed"] == 1
    assert summary["receipts"][0]["confirmed_model"] == "gpt-live-1.1"
    assert (gl_dir / "ch0_user" / "gptlive-001-wake-geronimo.wav").is_file()
    assert (gl_dir / "ch1_assistant" / "gptlive-001-wake-geronimo.wav").is_file()


def test_p0_deferred_barge_in_preserves_all_pcm_packets():
    import asyncio
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    class Worker:
        async def ask_async(self, question):
            return "Here is the complete result."

    class Foreground:
        async def foreground_turn_stream(self, *a, **kw):
            yield {"delta": {"content": "Hello."}, "finish_reason": "stop"}

    class Listener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            async for _ in audio:
                pass
            return ""

    class Speaker:
        async def frames(self, text):
            for i in range(10):
                yield struct.pack("<f", (i + 1) / 100) * 1920

    async def scenario():
        app = application(
            {"local": Worker()}, "local", Speaker(), Listener(),
            foreground=Foreground(), model_turns=True, natural_persona=True,
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                frames, events = [], []
                await ws.send_json({"kind": "enable_readout"})
                await ws.send_json({"kind": "delegate", "question": "Say hi."})
                while True:
                    try:
                        m = await ws.receive(timeout=1.2)
                    except asyncio.TimeoutError:
                        break
                    if m.type == WSMsgType.BINARY:
                        frames.append(struct.unpack("<II", m.data[:8]))
                        if len(frames) == 3:
                            await ws.send_json({"kind": "mic_start", "capture_epoch": 1, "barge_probe": True})
                    elif m.type == WSMsgType.TEXT:
                        ev = m.json()["kind"]
                        events.append(ev)
                        if ev == "microphone_listening":
                            await ws.send_bytes(struct.pack("<f", 0.25) * 1920)
                            await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                    else:
                        break
                assert len(frames) == 10, f"Expected all 10 PCM packets, got {frames}"
                assert "speech_alignment" in events

    asyncio.run(scenario())



def test_p1_session_mute_policy_vetoes_distractors_and_wakes_on_cue():
    import asyncio
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    called_texts = []

    class Worker:
        async def ask_async(self, q):
            return "Background result."

        async def foreground_turn_stream(self, *args, **kwargs):
            yield ("text", "unused")

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.11) * 1920

    class Listener:
        partial_endpoint = True
        count = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.count += 1
            async for _ in audio:
                pass
            if self.count == 1:
                return "Stay silent until I say Geronimo."
            if self.count == 8:
                return "Geronimo, what is two plus two?"
            return f"Distractor number {self.count - 1}."

    class Fg:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), **kw):
            called_texts.append(text)
            yield dict(delta=dict(content="Four."), finish_reason="stop")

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
                            assert turn_idx == 8, f"Leaked PCM on turn {turn_idx}"
                            if kind == "pcm":
                                return
                        elif m.json()["kind"] == kind:
                            return

                await wait_for("ready", 0)
                await ws.send_json({"kind": "enable_readout"})
                await wait_for("readout_enabled", 0)
                for i in range(1, 9):
                    if i > 1:
                        await asyncio.sleep(1.35)
                    await ws.send_json({"kind": "mic_start", "capture_epoch": i})
                    await wait_for("microphone_listening", i)
                    await ws.send_bytes(struct.pack("<f", 0.25) * 1920)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": i})
                    await wait_for("pcm" if i == 8 else "foreground_silent", i)
        assert called_texts == ["Geronimo, what is two plus two?"]

    asyncio.run(scenario())



def test_p2_split_stay_silent_tool_emits_no_spoken_fallback():
    import asyncio
    from duplex_v2.speech import foreground_events

    async def gen_char():
        for ch in "stay_silent":
            yield dict(delta=dict(tool_calls=[dict(index=0, id="t", function=dict(name=ch, arguments=""))]), finish_reason=None)
        yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(name="", arguments='{"reason":"quiet"}'))]), finish_reason="tool_calls")

    events = asyncio.run((lambda: _collect_events(gen_char()))())
    assert events == [("tool", ("stay_silent", '{"reason":"quiet"}'))]


async def _collect_events(stream):
    from duplex_v2.speech import foreground_events
    return [ev async for ev in foreground_events(stream, allow_live_fallbacks=True)]


def test_track_b_causal_echo_cutoff_and_nemotron_catalog():
    from duplex_v2.audio_native import ENCODER_CATALOG, THINKER_CATALOG
    from duplex_v2.track_b_train import mix_room_echo

    assert "nemotron-fastconformer-0.6b" in ENCODER_CATALOG
    assert ENCODER_CATALOG["nemotron-fastconformer-0.6b"].frame_rate_hz == 12.5
    assert ENCODER_CATALOG["nemotron-fastconformer-0.6b"].d_audio == 1024
    assert "qwen4-35b-a3b" in THINKER_CATALOG

    user = np.zeros(24000, dtype=np.float32)
    asst = np.ones(24000, dtype=np.float32)
    mixed = mix_room_echo(user, asst, gain=0.5, delay_ms=20, sample_rate_hz=24000, causal_cutoff_ms=250)
    # 20 ms delay = 480 samples; 250 ms cutoff = 6000 samples -> nonzero only in [480, 6480)
    assert float(np.max(np.abs(mixed[:480]))) == 0.0
    assert float(np.max(np.abs(mixed[6480:]))) == 0.0
    assert float(np.min(mixed[480:6480])) == 0.5


def test_track_b_per_token_kl_invariant_and_wer():
    from duplex_v2.track_b_train import _eval_wer_summary, _per_token_topk_kl, _word_error_rate

    assert _word_error_rate("The train leaves at 14:15.", "the train leaves at 14 15") == (0, 6)
    summary = _eval_wer_summary([
        {"expected_transcript": "Hello world", "generated_transcript": "hello world", "stopped_on_eos": True},
        {"expected_transcript": "Good morning", "generated_transcript": "good evening", "stopped_on_eos": False},
    ])
    assert summary["eval_wer"] == 0.25
    assert summary["eval_word_overlap"] == 0.75
    assert summary["eval_eos_rate"] == 0.5

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(0)
    s_logits = torch.randn(1, 1, 64)
    t_logits = torch.randn(1, 1, 64)
    s_logp_short = F.log_softmax(s_logits.expand(1, 4, 64).contiguous(), dim=-1)
    t_prob_short = F.softmax(t_logits.expand(1, 4, 64).contiguous(), dim=-1)
    s_logp_long = F.log_softmax(s_logits.expand(1, 40, 64).contiguous(), dim=-1)
    t_prob_long = F.softmax(t_logits.expand(1, 40, 64).contiguous(), dim=-1)
    kl_short = float(_per_token_topk_kl(s_logp_short, t_prob_short).item())
    kl_long = float(_per_token_topk_kl(s_logp_long, t_prob_long).item())
    assert kl_short > 0.0
    assert abs(kl_short - kl_long) < 1e-5


def test_track_b_talker_bridge_2048_shapes():
    torch = pytest.importorskip("torch")
    from duplex_v2.track_b_train import build_hidden_state_talker_bridge

    bridge = build_hidden_state_talker_bridge(d_thinker=2048, bottleneck_dim=256, d_talker=2048)
    h = torch.randn(2, 12, 2048, requires_grad=True)
    spk = torch.randn(1, 1, 2048)
    out = bridge(h, speaker_embed=spk)
    assert out.shape == (2, 12, 2048)
    out.pow(2).mean().backward()
    assert h.grad is not None and h.grad.shape == (2, 12, 2048)
    assert sum(p.numel() for p in bridge.parameters()) == 2048 * 256 + 256 * 2048 + 2 * (2048 + 2048)


def test_track_b_live_floor_action_parser():
    from duplex_v2.track_b_live import parse_track_b_floor_action

    assert parse_track_b_floor_action("") == ("stay_silent", "")
    assert parse_track_b_floor_action("<|stay_silent|>") == ("stay_silent", "")
    assert parse_track_b_floor_action("<|wait|>") == ("wait", "")
    assert parse_track_b_floor_action("<|backchannel|> Mm-hmm.") == ("backchannel", "Mm-hmm.")
    assert parse_track_b_floor_action("Hello there.") == ("speak", "Hello there.")


def test_live_track_b_audio_native_room_bypasses_asr_and_honors_floor_actions():
    import asyncio
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    asr_calls = []
    engine_calls = []

    class Worker:
        async def ask_async(self, q):
            return "Background result."

        async def foreground_turn_stream(self, *args, **kwargs):
            yield ("text", "unused")

    class Listener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            asr_calls.append(1)
            async for _ in audio:
                pass
            return "should not run"

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.12) * 480

    class FakeTrackBEngine:
        def respond_stream_from_pcm(self, wav_pcm, *, sample_rate_hz=24_000, max_new_tokens=64):
            engine_calls.append((len(wav_pcm), sample_rate_hz))
            if len(engine_calls) == 1:
                yield ("floor_action", "stay_silent")
                yield ("meta", {"ear_ms": 70.0, "ttft_ms": 180.0, "total_ms": 185.0})
            else:
                yield ("floor_action", "speak")
                yield ("text_delta", "Hello ")
                yield ("text_delta", "from Track B.")
                yield ("meta", {"ear_ms": 72.0, "ttft_ms": 190.0, "total_ms": 260.0})

    async def scenario():
        app = application(
            {"local": Worker()}, "local", Speaker(), Listener(),
            track_b_engine=FakeTrackBEngine(), neural_vad=False,  # Single synthetic DC frame.
        )
        async with TestClient(TestServer(app, host="127.0.0.1")) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = await ws.receive_json()
                assert ready["track_b_available"] is True
                assert ready["active_track"] == "track_b"
                await ws.send_json({"kind": "enable_readout"})
                assert (await ws.receive_json())["kind"] == "readout_enabled"

                async def recv_kind(target):
                    while True:
                        msg = await ws.receive_json()
                        if msg.get("kind") == target:
                            return msg

                # Turn 1: Track B emits stay_silent -> 0 PCM bytes, ASR untouched
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                await recv_kind("microphone_listening")
                await ws.send_bytes(struct.pack("<f", 0.2) * 1920)
                await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                seen = []
                while "foreground_silent" not in seen:
                    m = await ws.receive(timeout=2)
                    assert m.type == WSMsgType.TEXT, "Unexpected PCM on stay_silent"
                    seen.append(m.json()["kind"])

                # Turn 2: Track B speaks directly from raw PCM
                await ws.send_json({"kind": "mic_start", "capture_epoch": 2})
                await recv_kind("microphone_listening")
                await ws.send_bytes(struct.pack("<f", 0.2) * 1920)
                await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                got_fg = got_pcm = False
                while not (got_fg and got_pcm):
                    m = await ws.receive(timeout=2)
                    if m.type == WSMsgType.BINARY:
                        got_pcm = True
                    elif m.json().get("kind") == "foreground_result":
                        assert m.json()["text"] == "Hello from Track B."
                        assert m.json()["source"] == "track_b"
                        got_fg = True

                # Toggle track_b -> track_a cleanly
                await ws.send_json({"kind": "select_track", "track": "track_a"})
                assert (await recv_kind("track_selected")) == {"kind": "track_selected", "track": "track_a"}

        assert asr_calls == []
        assert len(engine_calls) == 2 and all(n == 1920 and sr == 24_000 for n, sr in engine_calls)

    asyncio.run(scenario())



def test_p1_mute_policy_arms_on_uncommitted_240ms_probe_and_phonetic_wake():
    import asyncio
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import _extract_silence_cue, _matches_wake_cue, application

    assert _extract_silence_cue("Stay silent until I say Geronimo, okay?") == "Geronimo"
    assert _extract_silence_cue("Keep quiet until you hear the word Bluebell and then answer") == "Bluebell"
    assert _matches_wake_cue("Jeronymo, what is two plus two?", "Geronimo") is True
    assert _matches_wake_cue("Just talking to myself.", "Geronimo") is False

    called_texts = []

    class Worker:
        async def ask_async(self, q):
            return "Background result."

        async def foreground_turn_stream(self, *args, **kwargs):
            yield ("text", "unused")

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.11) * 1920

    class Listener:
        partial_endpoint = True
        count = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.count += 1
            texts = {
                1: "Stay silent until I say Geronimo, okay?",
                2: "Still just adjusting my mic here.",
                3: "Jeronymo, what is two plus two?",
            }
            text = texts[self.count]
            on_partial(text, 1280)
            async for _ in audio:
                pass
            return text

    class Fg:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), **kw):
            called_texts.append(text)
            yield dict(delta=dict(content="Four."), finish_reason="stop")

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
                            assert turn_idx == 3, f"Leaked PCM on turn {turn_idx}"
                            if kind == "pcm":
                                return
                        elif m.json()["kind"] == kind:
                            return

                await wait_for("ready", 0)
                await ws.send_json({"kind": "enable_readout"})
                await wait_for("readout_enabled", 0)
                for i in range(1, 4):
                    if i > 1:
                        await asyncio.sleep(1.35)
                    await ws.send_json({"kind": "mic_start", "capture_epoch": i})
                    await wait_for("microphone_listening", i)
                    await ws.send_bytes(struct.pack("<f", 0.25) * 1920)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": i})
                    await wait_for("pcm" if i == 3 else "foreground_silent", i)
        assert called_texts == ["Jeronymo, what is two plus two?"]

    asyncio.run(scenario())



def test_track_a_lora_sft_formats_serving_request_and_peft_config():
    from duplex_v2.track_a_lora_sft import (
        PEFT_TARGET_MODULES,
        build_peft_adapter_config,
        format_track_a_sft_example,
        split_track_a_by_episode,
    )

    row_silent = {
        "episode_id": "ep-1",
        "regime": "conditional_silence_and_wake_cue",
        "messages": [
            {"role": "system", "content": "old"},
            {"role": "user", "content": "Stay silent until I say Geronimo."},
            {"role": "assistant", "content": "[stayed silent]"},
            {"role": "user", "content": "Just testing the mic."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "stay_silent", "arguments": '{"reason":"conditional_silence"}'}}],
            },
        ],
    }
    row_wake = {
        "episode_id": "ep-2",
        "regime": "conditional_silence_and_wake_cue",
        "messages": [
            {"role": "system", "content": "old"},
            {"role": "user", "content": "Geronimo, what is 2+2?"},
            {"role": "assistant", "content": "Four."},
        ],
    }
    f_s = format_track_a_sft_example(row_silent)
    assert f_s["expects_stay_silent"] is True
    assert f_s["request"]["messages"][0]["role"] == "system"
    assert f_s["request"]["messages"][-1]["content"].startswith("[pause_ms=240]\n")
    assert any(t["function"]["name"] == "stay_silent" for t in f_s["request"]["tools"])
    assert len(f_s["request"]["messages"]) == 4  # system + 2 history + current user

    f_w = format_track_a_sft_example(row_wake)
    assert f_w["expects_stay_silent"] is False

    tr, ev = split_track_a_by_episode([row_silent, row_wake], eval_fraction=0.5, seed=7)
    assert {r["episode_id"] for r in tr}.isdisjoint({r["episode_id"] for r in ev})

    cfg = build_peft_adapter_config(16, base_model_name_or_path="/tmp/v9b")
    assert cfg["peft_type"] == "LORA"
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 16
    assert cfg["target_modules"] == PEFT_TARGET_MODULES


def test_speech_activity_gate_rejects_impulse_tap_and_accepts_speech():
    import numpy as np
    from duplex_v2.vad import SpeechActivityGate

    gate = SpeechActivityGate()
    assert gate.backend == "acoustic_formant_fallback"

    # 15 ms sharp desk-tap impulse inside 300 ms silence.
    sr = 24_000
    tap = np.zeros(int(sr * 0.30), dtype=np.float32)
    tap[1000 : 1000 + int(sr * 0.015)] = 0.8
    assert gate.has_speech(tap, sample_rate_hz=sr) is False

    # 250 ms voiced formant-band harmonic signal (600 Hz + 1200 Hz).
    t = np.arange(int(sr * 0.25), dtype=np.float32) / sr
    speech = 0.2 * (np.sin(2 * np.pi * 600 * t) + 0.6 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32)
    assert gate.has_speech(speech, sample_rate_hz=sr) is True


def test_track_b_live_room_passes_audio_history_and_rejects_tap_with_neural_vad():
    import asyncio
    import numpy as np
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    seen_histories = []

    class Worker:
        async def ask_async(self, q):
            return "Background result."

        async def foreground_turn_stream(self, *args, **kwargs):
            yield ("text", "unused")

    class Listener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            async for _ in audio:
                pass
            return "unused"

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.12) * 480

    class StatefulTrackBEngine:
        def respond_stream_from_pcm(self, wav_pcm, *, sample_rate_hz=24_000, max_new_tokens=64, audio_history=None):
            seen_histories.append(list(audio_history or []))
            if len(seen_histories) == 1:
                yield ("floor_action", "stay_silent")
                yield ("meta", {"ear_ms": 60.0, "ttft_ms": 120.0, "total_ms": 125.0, "audio_embeds": "emb-0"})
            else:
                yield ("floor_action", "speak")
                yield ("text_delta", "Six ")
                yield ("text_delta", "sides.")
                yield ("meta", {"ear_ms": 60.0, "ttft_ms": 120.0, "total_ms": 180.0, "audio_embeds": "emb-1"})

    sr = 24_000
    t = np.arange(int(sr * 0.24), dtype=np.float32) / sr
    speech_bytes = (0.2 * (np.sin(2 * np.pi * 600 * t) + 0.5 * np.sin(2 * np.pi * 1200 * t))).astype("<f4").tobytes()
    tap = np.zeros(int(sr * 0.24), dtype=np.float32)
    tap[500:740] = 0.8
    tap_bytes = tap.astype("<f4").tobytes()

    async def scenario():
        app = application({"local": Worker()}, "local", speaker=Speaker(), listener=Listener(),
                          foreground=Worker(), model_turns=True, natural_persona=True,
                          track_b_engine=StatefulTrackBEngine(), neural_vad=True)
        async with TestClient(TestServer(app)) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = (await ws.receive(timeout=3)).json()
                assert ready.get("neural_vad") == "acoustic_formant_fallback"
                assert ready.get("track_b_available") is True

                await ws.send_json({"kind": "enable_readout"})
                while (await ws.receive(timeout=3)).json().get("kind") != "readout_enabled":
                    pass

                async def wait_for(kind):
                    while True:
                        m = await ws.receive(timeout=3)
                        if m.type == WSMsgType.BINARY:
                            if kind == "pcm":
                                return m
                        elif m.json().get("kind") == kind:
                            return m.json()

                async def send_pcm(raw):
                    for off in range(0, len(raw), 7680):
                        await ws.send_bytes(raw[off : off + 7680])

                # Turn 0: sharp desk tap -> rejected by VAD before Track B runs.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1})
                await wait_for("microphone_listening")
                await send_pcm(tap_bytes)
                await ws.send_json({"kind": "mic_end", "capture_epoch": 1})
                ev0 = await wait_for("foreground_silent")
                assert ev0.get("reason") == "vad_non_speech"

                # Turn 1: real speech -> Track B returns stay_silent and stores ("emb-0", "<|stay_silent|>").
                await ws.send_json({"kind": "mic_start", "capture_epoch": 2})
                await wait_for("microphone_listening")
                await send_pcm(speech_bytes)
                await ws.send_json({"kind": "mic_end", "capture_epoch": 2})
                await wait_for("foreground_silent")

                # Turn 2: real speech -> Track B receives prior audio_history and speaks.
                await ws.send_json({"kind": "mic_start", "capture_epoch": 3})
                await wait_for("microphone_listening")
                await send_pcm(speech_bytes)
                await ws.send_json({"kind": "mic_end", "capture_epoch": 3})
                ev2 = await wait_for("foreground_result")
                assert ev2.get("text") == "Six sides."

    asyncio.run(scenario())

    assert len(seen_histories) == 2
    assert seen_histories[0] == []
    assert seen_histories[1] == [("emb-0", "<|stay_silent|>")]


def test_expanded_silence_cues_and_reason_extraction():
    from duplex_v2.live import _extract_cue_from_reason, _extract_silence_cue

    assert _extract_silence_cue("Stop talking until I say Geronimo.") == "Geronimo"
    assert _extract_silence_cue("Don't say anything until you hear the keyword Geronimo, okay?") == "Geronimo"
    assert _extract_silence_cue("Mute yourself until I say, um, Geronimo please") == "Geronimo"
    assert _extract_silence_cue("Wait until I say the magic word Albatross!") == "Albatross"
    assert _extract_silence_cue("Only reply after I say blue fox.") == "blue fox"
    assert _extract_silence_cue("What is the weather in London?") is None

    assert _extract_cue_from_reason("Waiting for the keyword Geronymo") == "Geronymo"
    assert _extract_cue_from_reason("Silent until the user says Geronimo.") == "Geronimo"
    assert _extract_cue_from_reason("The speaker asked me to stay silent") is None


def test_stay_silent_tool_leaked_delta_arms_mute_and_vad_gates_pause():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    s1_calls = []

    class Worker:
        async def ask_async(self, q):
            return "unused"

    class LeakingSilenceForeground:
        async def foreground_turn_stream(self, text, **kw):
            s1_calls.append(text)
            if len(s1_calls) == 1:
                yield {"delta": {"content": "I will keep quiet until you say it."}}
                yield {
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "name": "stay_silent",
                                "arguments": '{"reason":"Waiting for the keyword Geronymo"}',
                            },
                        }]
                    },
                    "finish_reason": "tool_calls",
                }
            else:
                yield {"delta": {"content": "Back again!"}, "finish_reason": "stop"}

    turn_texts = ["Hold on please", "Random distractor", "Geronimo what is up"]
    turn_idx = {"i": 0}

    class PartialListener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            idx = turn_idx["i"]
            turn_idx["i"] += 1
            async for _ in audio:
                pass
            return turn_texts[idx]

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.1) * 480

    sr = 24_000
    t = np.arange(1920, dtype=np.float32) / sr
    voiced_frame = (0.2 * (np.sin(2 * np.pi * 600 * t) + 0.5 * np.sin(2 * np.pi * 1200 * t))).astype("<f4").tobytes()
    quiet_frame = np.zeros(1920, dtype="<f4").tobytes()
    events_log = []

    async def scenario():
        app = application(
            {"local": Worker()}, "local", speaker=Speaker(), listener=PartialListener(),
            foreground=LeakingSilenceForeground(), model_turns=True, natural_persona=True,
            neural_vad=True, audit=events_log.append,
        )
        async with TestClient(TestServer(app)) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                await ws.receive_json()
                await ws.send_json({"kind": "enable_readout"})
                while (await ws.receive_json()).get("kind") != "readout_enabled":
                    pass

                async def run_utterance(epoch):
                    await ws.send_json({"kind": "mic_start", "capture_epoch": epoch})
                    while True:
                        m = await ws.receive(timeout=3)
                        if m.type == WSMsgType.TEXT and m.json().get("kind") == "microphone_listening":
                            break
                    await ws.send_bytes(voiced_frame)
                    await ws.send_bytes(voiced_frame)
                    await ws.send_bytes(quiet_frame)
                    await ws.send_json({"kind": "mic_end", "capture_epoch": epoch})
                    got = []
                    for _ in range(12):
                        try:
                            m = await ws.receive(timeout=0.35)
                        except asyncio.TimeoutError:
                            break
                        if m.type == WSMsgType.TEXT:
                            got.append(m.json())
                            if m.json().get("kind") in ("foreground_silent", "foreground_result"):
                                break
                    return got

                ev1 = await run_utterance(1)
                assert any(e.get("kind") == "foreground_silent" and e.get("armed") is True and e.get("cue") == "Geronymo" for e in ev1), ev1
                assert any(e.get("kind") == "conditional_silence_armed" and e.get("source") == "stay_silent_tool" for e in events_log)

                ev2 = await run_utterance(2)
                assert any(e.get("kind") == "foreground_silent" and e.get("armed") is True for e in ev2), ev2
                assert len(s1_calls) == 1, f"Distractor should not reach S1, got {s1_calls}"

                ev3 = await run_utterance(3)
                assert any(e.get("kind") == "foreground_result" and "Back again" in e.get("text", "") for e in ev3), ev3
                assert len(s1_calls) == 2

    asyncio.run(scenario())



def test_ready_payload_includes_voice_catalog(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.voice_bank import VoiceSpeakerRouter

    class Worker:
        async def ask_async(self, q):
            return "ok"

    class Speaker:
        async def frames(self, txt):
            yield struct.pack("<f", 0.1) * 480

    router = VoiceSpeakerRouter(
        {"charlotte": Speaker(), "george": Speaker()},
        "charlotte",
        {
            "charlotte": {"voice_id": "charlotte", "display_name": "Charlotte", "accent": "British RP", "gender_style": "Female"},
            "george": {"voice_id": "george", "display_name": "George", "accent": "British English", "gender_style": "Male"},
        },
    )

    async def scenario():
        app = application({"local": Worker()}, "local", voice_bank=router)
        async with TestClient(TestServer(app)) as c:
            async with c.ws_connect("/ws", origin=str(c.make_url("/")).rstrip("/")) as ws:
                ready = await ws.receive_json()
                assert ready["voices"] == ["charlotte", "george"]
                assert ready["active_voice"] == "charlotte"
                assert len(ready["voice_catalog"]) == 2
                assert ready["voice_catalog"][1]["display_name"] == "George"
                await ws.send_json({"kind": "select_voice", "voice": "george"})
                ack = await ws.receive_json()
                assert ack == {"kind": "voice_selected", "voice": "george"}

    asyncio.run(scenario())



def test_sparse_action_rows_roundtrip_and_contrast(tmp_path):
    import torch
    from duplex_v2.audio_native import verify_freeze_invariants
    from duplex_v2.foreground_contract import TRACK_B_ACTIONS, ensure_track_b_action_tokens
    from duplex_v2.track_b_train import (
        install_action_rows, effective_action_rows, apply_stage2_lora_bundle, contrastive_target_loss,
    )

    class Tokenizer:
        vocab = dict(zip(TRACK_B_ACTIONS[:2], (248077, 248078)))

        def get_vocab(self):
            return dict(self.vocab)

        def add_tokens(self, tokens, special_tokens):
            assert special_tokens
            self.vocab[tokens[0]] = max(self.vocab.values()) + 1

        def encode(self, s, **kw):
            return [self.vocab[s]] if s in self.vocab else [2, 3]

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(248320, 4)
            self.lm_head = torch.nn.Linear(4, 248320, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def set_input_embeddings(self, layer):
            self.embed_tokens = layer

    core, tok = Core(), Tokenizer()
    torch.manual_seed(7)
    emb, head = install_action_rows(core, tok)
    assert ensure_track_b_action_tokens(tok) == (248077, 248078, 248079, 248080)
    assert torch.allclose(emb.effective()[2], emb.weight[2:4].mean(0), atol=1e-6)
    assert verify_freeze_invariants([(n, p.requires_grad) for n, p in core.named_parameters()], stage=2)["trainable_count"] == 2
    for key in ("lm_head.weight", "model.embed_tokens.weight", "model.layers.0.mlp.experts.0.action_delta"):
        with pytest.raises(ValueError):
            verify_freeze_invariants([(key, True)], stage=2)
    ids = torch.tensor([248077])
    opt = torch.optim.SGD([emb.action_delta, head.action_delta], lr=0.01)

    def objective():
        logp = head(emb(ids))[0].log_softmax(-1)
        return contrastive_target_loss(-logp[248079], -logp[248078])

    loss = objective()
    loss.backward()
    assert all(layer.action_delta.grad.abs().sum() > 0 for layer in (emb, head))
    opt.step()
    assert objective().item() < loss.item()
    path = tmp_path / "adapter.pt"
    torch.save({"action_rows": effective_action_rows(core)}, path)
    other = Core()
    old = other.lm_head.weight[10].clone()
    apply_stage2_lora_bundle(other, torch.load(path, weights_only=True), "cpu")
    assert torch.equal(other.lm_head.weight[10], old)
    assert torch.equal(other.lm_head.weight[248077:248081], head.effective())
    assert torch.equal(other.embed_tokens.weight[248077:248081], emb.effective())


def test_track_b_delegate_action_and_spoken_qa_scorer():
    from duplex_v2.track_b_live import parse_track_b_action_detail, parse_track_b_floor_action
    from duplex_v2.track_b_train import score_spoken_qa_row

    act, spoken, dq = parse_track_b_action_detail(
        "<|delegate|> Checking live trains now. || Paddington to Bristol status"
    )
    assert act == "delegate"
    assert spoken == "Checking live trains now."
    assert dq == "Paddington to Bristol status"
    assert parse_track_b_floor_action("<|stay_silent|>") == ("stay_silent", "")
    assert parse_track_b_floor_action("Six sides.") == ("speak", "Six sides.")

    assert score_spoken_qa_row(
        {"id": "m1", "category": "arithmetic", "transcript": "What is 12 times 8?", "expected_answer": "96"},
        "That is 96.",
    )["correct"] is True
    echo_math = score_spoken_qa_row(
        {"id": "m2", "category": "arithmetic", "transcript": "One hundred and thirty-eight pounds four ways.", "expected_answer": "34"},
        "One hundred and thirty-eight pounds four ways.",
    )
    assert echo_math["correct"] is False
    assert echo_math["non_echo"] is False

    assert score_spoken_qa_row(
        {"id": "q1", "category": "general_qa", "transcript": "What is the capital of Finland?", "keywords": ["helsinki"]},
        "Helsinki.",
    )["correct"] is True
    assert score_spoken_qa_row(
        {"id": "q2", "category": "general_qa", "transcript": "How many metres are in a kilometre?", "keywords": ["1000", "thousand"]},
        "There are 1,000 metres in a kilometre.",
    )["correct"] is True
    assert score_spoken_qa_row(
        {"id": "e1", "category": "uk_entity", "transcript": "My postcode is SW1A 1AA.", "expected_answer": "SW1A 1AA"},
        "SW1A 1AA",
    )["correct"] is True
    assert score_spoken_qa_row(
        {"id": "m3", "category": "arithmetic", "transcript": "What is eighteen times eleven?", "expected_answer": "198"},
        "Eighteen times eleven is one hundred and ninety-eight.",
    )["correct"] is True
    assert score_spoken_qa_row(
        {"id": "m4", "category": "arithmetic", "transcript": "What is 76 minus 24?", "expected_answer": "52"},
        "That’s seventy-six minus twenty-four, which leaves fifty-two.",
    )["correct"] is True
    assert score_spoken_qa_row(
        {"id": "e2", "category": "uk_entity", "transcript": "My postcode is GL1 2TG.", "expected_answer": "GL1 2TG"},
        "G L one two t g.",
    )["correct"] is True


def test_audio_complexity_router_fit_and_roundtrip(tmp_path):
    import numpy as np
    from duplex_v2.delegation_utility import (
        AudioComplexityRouterHead,
        expects_spelling,
        fit_audio_complexity_router,
    )

    rng = np.random.default_rng(7)
    easy = rng.normal(loc=[-1.5, 0.0, 0.0, 0.0], scale=0.25, size=(12, 4))
    hard = rng.normal(loc=[1.5, 0.0, 0.0, 0.0], scale=0.25, size=(12, 4))
    X = np.vstack([easy, hard])
    y = np.array([0] * 12 + [1] * 12, dtype=np.float32)

    head = fit_audio_complexity_router(X, y, l2=0.5, target_precision=0.90)
    assert head.should_trigger_shadow_s2(hard[0]) is True
    assert head.should_trigger_shadow_s2(easy[0]) is False

    out = tmp_path / "router_head.json"
    head.to_json(out)
    reloaded = AudioComplexityRouterHead.from_json(out)
    assert abs(reloaded.probability(hard[0]) - head.probability(hard[0])) < 1e-6
    assert reloaded.threshold == head.threshold
    assert expects_spelling("Could you spell that postcode for me?") is True


def test_qwen4_s2_pin_and_think_block_stripping():
    from duplex_v2.providers import LocalVLLM, QWEN4_S2_PIN, _clean_spoken_worker_reply

    assert QWEN4_S2_PIN["repo"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert QWEN4_S2_PIN["revision"] == "4d35041fcd017a5608bd83bb65388757919d029c"
    assert QWEN4_S2_PIN["reasoning_parser"] == "qwen4"
    cleaned = _clean_spoken_worker_reply("<think>internal draft</think>\n**London** is the capital.")
    assert cleaned == "London is the capital."
    worker = LocalVLLM("qwen4-s2", "http://127.0.0.1:18126/v1/chat/completions",
                       reasoning_budget=512, reasoning_effort="high")
    assert worker.reasoning_effort == "high"


def test_wave15_track_a_vs_track_b_benchmark_integrity():
    import json
    from pathlib import Path
    import re

    repo_root = Path(__file__).resolve().parent.parent
    report_path = repo_root / "docs" / "TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json"
    assert report_path.is_file(), "Missing Wave 15 Track A vs Track B benchmark artifact"
    data = json.loads(report_path.read_text(encoding="utf-8"))

    for key in ("title", "method", "lineage", "provenance", "slurm", "comparison", "blind_audit"):
        assert key in data, f"Missing top-level benchmark key: {key}"

    # Verify cryptographic SHA-256 ledger across all 34 archived GCS milestone objects.
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    objects = data["provenance"]["objects"]
    assert len(objects) == 34
    assert sum(obj["bytes"] for obj in objects.values()) == data["provenance"]["total_bytes"] == 228_084_271
    assert all(sha_re.match(obj["sha256"]) for obj in objects.values())
    assert all(j["state"] == "COMPLETED" and j["exit"] == "0:0" for j in data["slurm"])

    # Verify matched Track A vs Track B empirical scores and zero-cap Stage 3 v5 termination at penalty 1.10.
    arms = data["comparison"]["arms"]
    assert arms["A"]["qa"]["total"] == 47 and arms["A"]["qa"]["uk_entity"] == 11
    assert arms["B12"]["qa"]["total"] == 51 and arms["B12"]["qa"]["uk_entity"] == 20
    assert arms["B13"]["qa"]["total"] == 50 and arms["B13"]["qa"]["uk_entity"] == 20
    assert arms["A"]["noise"]["synthetic"]["false_speech"] == 0
    assert arms["A"]["noise"]["ami"]["false_speech"] == 0
    assert arms["B13"]["noise"]["synthetic"]["false_speech"] == 0
    assert arms["B13"]["noise"]["ami"]["false_speech"] == 0

    term_110 = data["comparison"]["panel"]["termination"]["1.10"]
    assert term_110["waveform_32_ab"]["path2"]["at_143_frames"] == 0
    assert term_110["voice_conditioned_ab"]["path2"]["at_143_frames"] == 0

    # Verify blinded multimodal audio audit commitments and zero clipping/click artifacts across all 32 WAVs.
    blind = data["blind_audit"]
    assert all(sha_re.match(v) for v in blind["commitments"].values())
    assert len(blind["rows"]) == 16
    metrics = blind["objective"]["metrics"]
    assert len(metrics) == 32
    assert all(m["clip_samples"] == 0 and m["click_candidates"] == 0 for m in metrics.values())



def test_stage2_replay_target_and_sparse_action_optimizer():
    from duplex_v2.track_b_train import (
        SYSTEM_TRACK_B_AUDIO_NATIVE, _stage2_replay_target, _stage2_action_group,
    )

    rec = {"transcript": "What is two plus six?", "system_prompt": "Transcribe this."}
    for key in ("teacher_reply", "thinker_target"):
        assert _stage2_replay_target({**rec, key: "Eight."}) == (SYSTEM_TRACK_B_AUDIO_NATIVE, "Eight.")
    assert _stage2_replay_target(rec) == ("Transcribe accurately in natural British English.", rec["transcript"])
    assert _stage2_action_group([], 2e-5) == {"params": [], "lr": 2e-5, "weight_decay": 0.01}


def test_silero_torchscript_resets_each_probe(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from duplex_v2.vad import SpeechActivityGate

    class TinyGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.score = torch.jit.trace(torch.nn.Identity(), torch.ones(1))
            self.register_buffer("count", torch.zeros(1))

        @torch.jit.export
        def reset_states(self):
            self.count.zero_()

        def forward(self, chunk, rate: int):
            assert rate == 16000 and chunk.size(1) == 512
            self.count.add_(0.25)
            return self.score(self.count.clone())

    path = tmp_path / "silero_vad.jit"
    scripted = torch.jit.script(TinyGate())
    scripted.save(str(path))
    monkeypatch.setenv("DUPLEX_SILERO_VAD_PATH", str(path))
    gate = SpeechActivityGate()
    assert gate.backend == "silero_vad_jit"
    for _ in range(2):
        assert gate.chunk_probabilities(np.ones(1536), sample_rate_hz=16000) == [0.25, 0.5, 0.75]


def test_stage2_projector_freeze_and_grounding_contract():
    import inspect
    import pytest
    import torch
    from duplex_v2 import track_b_train as t

    projector = torch.nn.Linear(2, 3)
    initial = {k: v.clone() for k, v in projector.state_dict().items()}
    lora, action = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    groups = t._stage2_groups(projector, [lora], [action], 0.01)
    assert not projector.training and not any(p.requires_grad for p in projector.parameters())
    assert len(groups) == 2 and groups[0]["params"][0] is lora and groups[1]["params"][0] is action
    assert t._projector_drift(projector, initial, True)["l2"] == 0
    assert len(t._stage2_groups(projector, [lora], [action], 0.01, False)) == 3
    with torch.no_grad():
        projector.weight.add_(1)
    with pytest.raises(AssertionError):
        t._projector_drift(projector, initial, True)
    assert inspect.signature(t.run_audio_grounding_screen).parameters["system_prompt"].default == (
        "Transcribe accurately in natural British English.")
    t._check_stage2_foils([{"rejected_target": "<|wait|>"}])
    for answer in ("42", "Paris.", "<|wait|> 42"):
        with pytest.raises(ValueError):
            t._check_stage2_foils([{"rejected_target": answer}])


def test_stage2_teacher_only_text_history_and_adapter_restoration():
    from types import SimpleNamespace
    import torch
    from duplex_v2 import track_b_train as t

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(80, 4)
            self.lm_head = torch.nn.Linear(4, 80)
            self.embedding.enabled = self.lm_head.enabled = True
            self.lm_head.scaling = 0.75

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, inputs_embeds, use_cache, logits_to_keep):
            assert not self.training and not torch.is_grad_enabled()
            assert not self.embedding.enabled and not self.lm_head.enabled and self.lm_head.scaling == 0
            assert inputs_embeds.shape[1] == 4
            return SimpleNamespace(logits=self.lm_head(inputs_embeds[:, -logits_to_keep:]))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"] == t.STAGE15_QA_SYSTEM
            assert t.STAGE15_QA_SYSTEM != t.SYSTEM_TRACK_B_AUDIO_NATIVE
            assert len(messages) == 3 and messages[1]["content"] == "Earlier."
            return "before__AUDIO__after"

        def encode(self, text, **kwargs):
            assert text == "beforeHello.after"
            return [1, 2, 3]

    core = Core()
    row = dict(history=[("user", "Earlier."), ("assistant", "<|stay_silent|>")],
               transcript="Lantern, hello.", teacher_transcript="Hello.", teacher_kl=True)
    values, indices, rest = t._stage2_teacher_topk(core, ["lm_head"], Tokenizer(), row, torch.tensor([[7, 8]]))
    assert rest.shape == (1, 2, 1) and (rest > 0).all()
    assert values.shape == indices.shape == (1, 2, 64)
    assert core.training and core.lm_head.scaling == 0.75 and core.embedding.enabled and core.lm_head.enabled


def test_stage2_remainder_kl_suppresses_excess_non_topk_action_mass():
    import torch
    from duplex_v2 import track_b_train as t

    # Keep substantial reference mass in the tail without summing 248k identical
    # small probabilities in float32 in the independent reference calculation.
    teacher = torch.full((1, 2, 248320), -30.0)
    teacher[..., :64] = 9
    teacher[..., 64:128] = 8
    top, indices, rest = t._stage2_teacher_partition(teacher)
    assert not (indices >= 248077).any()
    assert (rest > 0.1).all()
    student = teacher.clone()
    student[..., 248077:248081] = 12
    student.requires_grad_()
    kl = t._stage2_remainder_kl(student, top, indices, rest)
    teacher_probs = teacher.double().softmax(-1)
    p = torch.cat([teacher_probs.gather(-1, indices), teacher_probs[..., 64:].sum(-1, keepdim=True)], -1)
    q = student.double().softmax(-1)
    q = torch.cat([q.gather(-1, indices), q[..., 64:].sum(-1, keepdim=True)], -1)
    expected = (p * (p.log() - q.log())).sum(-1).mean()
    torch.testing.assert_close(kl.double(), expected, atol=2e-6, rtol=1e-5)
    kl.backward()
    assert student.grad[0, 0, 248079] > 0
    assert (student.grad[..., 248077:248081] > 0).all()
    assert torch.isfinite(student.grad).all()
    small = torch.randn(1, 3, 64)
    assert t._stage2_remainder_kl(small, *t._stage2_teacher_partition(small)).abs() < 1e-6


def test_stage2_joint_teacher_and_foil_preserves_ce_weight():
    import torch
    from duplex_v2 import track_b_train as t

    rec = dict(teacher_kl=True, teacher_transcript="What is two plus two?",
               rejected_target="<|delegate|>")
    t._check_stage2_foils([rec])
    assert t._stage2_use_teacher(rec, "Four.", use_replay=False, replay_system=None)
    ce, kl, rejected = [torch.tensor(v, requires_grad=True) for v in (1.5, 0.6, 2.0)]
    loss = t._stage2_loss(ce, kl=kl, rejected_ce=rejected)
    expected = 0.35 * ce + 0.65 * kl + 0.3 * torch.nn.functional.softplus(1 + ce - rejected)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(kl.grad, torch.tensor(0.65))
    torch.testing.assert_close(ce.grad + rejected.grad, torch.tensor(0.35))
    assert rejected.grad < 0
    torch.testing.assert_close(t._stage2_loss(ce, rejected_ce=rejected),
                               t.contrastive_target_loss(ce, rejected))
    assert t._stage2_loss(ce) is ce


def test_stage2_teacher_excludes_control_targets_and_private_history():
    from duplex_v2 import track_b_train as t

    row = {"transcript": "Hello", "teacher_kl": True, "history": [
        ("user", "Hello"), ("assistant", "<|stay_silent|>"),
        {"role": "assistant", "content": "<|delegate|> Checking. || Hello"},
    ]}
    for token in ("delegate", "stay_silent", "backchannel", "wait"):
        assert not t._stage2_use_teacher(row, f"   <|{token}|> Hello",
                                         use_replay=True, replay_system=t.SYSTEM_TRACK_B_AUDIO_NATIVE)
    assert t._stage2_teacher_history(row) == [("user", "Hello")]
    assert t._stage2_teacher_history(dict(row, regime="wake")) is None
    assert len(row["history"]) == 3
    for system, enabled in [(t.GROUNDING_TRANSCRIPTION, False), (t.SYSTEM_TRACK_B_AUDIO_NATIVE, True)]:
        assert t._stage2_use_teacher({"transcript": "Hello"}, "Hello",
                                     use_replay=True, replay_system=system) is enabled
    assert not t._stage2_use_teacher(dict(row, transcript=" "), "Four.", use_replay=False,
                                     replay_system=None)


def test_wave21_lora_scope_full_attention_only():
    import torch
    from duplex_v2.track_b_train import _wrap_stage2_lora
    model = torch.nn.ModuleList()
    for i in range(40):
        block = torch.nn.Module()
        block.mlp = torch.nn.ModuleDict({"gate": torch.nn.Linear(2, 2)})
        if i % 4 == 3:
            block.self_attn = torch.nn.ModuleDict({k + "_proj": torch.nn.Linear(2, 2) for k in "qkvo"})
        else:
            block.linear_attn = torch.nn.ModuleDict({"out_proj": torch.nn.Linear(2, 2)})
        model.append(block)
    model.requires_grad_(False)
    names = _wrap_stage2_lora(model, 2, 0)
    assert len(names) == 40 and all(".self_attn." in n for n in names)
    assert sum(p.requires_grad for p in model.parameters()) == 80
    assert not any(p.requires_grad for n, p in model.named_parameters() if "linear_attn" in n or "mlp" in n)


def test_wave21_first_margin_single_pass_and_foil_validation():
    import torch
    import pytest
    from duplex_v2 import track_b_train as t
    core = torch.nn.Linear(4, 8)
    calls = []
    core.register_forward_hook(lambda *a: calls.append(True))
    z = core(torch.ones(1, 20, 4))
    ids = torch.zeros(1, 20, dtype=torch.long)
    expected = 0.35 * torch.nn.functional.softplus(2 + z[0, 0, 1:3] - z[0, 0, 0]).mean()
    for n in (1, 2, 20):
        logits = z[:, :n]
        y = ids[:, :n]
        target = "<|wait|>" if n <= 2 else "A complete sentence."
        diff = t._position_loss(logits, y, target, [0, 1, 1, 2]) - t._position_loss(logits, y, target, [])
        torch.testing.assert_close(t.first_token_margin_loss(logits[0, 0], 0, [0, 1, 1, 2]), expected)
        assert diff.item() == 0  # No actions in this synthetic vocabulary.
        assert t.first_token_margin_loss(logits[0, 0], 0, [0]).item() == 0
    assert calls == [True]
    with pytest.raises(ValueError):
        t._check_stage2_foils([{"rejected_targets": ["Yes.", "42"]}])
    assert len(t._stage2_foils({"rejected_target": "Yes.", "rejected_targets": ["<|wait|>"]})) == 2


def test_group_margin_pools_all_words_without_diluting_other_controls(monkeypatch):
    import torch
    from torch.nn.functional import softplus
    from duplex_v2 import track_b_train as t

    monkeypatch.setattr(t, "TRACK_B_ACTION_TOKEN_IDS", (3, 4, 5, 6))
    z = torch.tensor([1., -1., 4., .5, -.2, .7, 1.4, 3.], requires_grad=True)
    spoken = z[[0, 1, 2, 7]].logsumexp(0)
    for c in t.TRACK_B_ACTION_TOKEN_IDS:
        loss = t.action_group_margin_loss(z, c, [0, 1, c, 0])
        torch.testing.assert_close(loss, 0.4 * softplus(2 + spoken - z[c]))
        grad, = torch.autograd.grad(loss, z)
        assert grad[c] < 0 and (grad[[0, 1, 2, 7]] > 0).all()
        other = 6 if c != 6 else 3
        extra = t.action_group_margin_loss(z, c, [0, other, other])
        torch.testing.assert_close(extra, loss + 0.4 * softplus(2 + z[other] - z[c]))
    for word in (0, 1, 7):
        loss = t.action_group_margin_loss(z, word, [3, 5, 5, 6])
        torch.testing.assert_close(loss, 0.4 * softplus(2 + z[[3, 5, 6]] - spoken).sum())
        grad, = torch.autograd.grad(loss, z)
        assert (grad[[3, 5, 6]] > 0).all() and (grad[[0, 1, 2, 7]] < 0).all()
    assert t.action_group_margin_loss(z, 0, [1, 2]).item() == 0


def test_position_group_margin_only_uses_first_step():
    import torch
    from duplex_v2 import track_b_train as t
    z = torch.zeros(1, 2, 248320, requires_grad=True)
    y = torch.tensor([[248079, 42]])
    for n in (1, 2):
        args = z[:, :n], y[:, :n], "<|stay_silent|>"
        delta = t._position_loss(*args, [9, 10]) - t._position_loss(*args, [])
        torch.testing.assert_close(delta, t.action_group_margin_loss(z[0, 0], 248079, [9]))
        grad, = torch.autograd.grad(delta, z)
        assert grad[0, 0, 4000] > 0 and grad[0, 0, 248079] < 0 and not grad[:, 1].any()


def test_verbatim_query_ce_and_spoken_continuation_kl():
    import torch
    import torch.nn.functional as F
    from duplex_v2 import track_b_train as t
    class Tokens:
        def decode(self, ids, skip_special_tokens):
            words = ["<|delegate|>", " Let me check", " |", "|", " 17", " kg", "<|im_end|>"]
            return "".join(words[i] for i in ids if not skip_special_tokens or i not in (0, 6))
    y = torch.arange(7).view(1, -1)
    q = t._delegate_query_start(Tokens(), y)
    assert q == 4
    assert t._delegate_query_start(Tokens(), y[:, :4]) is None
    z = torch.randn(1, 7, 110, requires_grad=True)
    teacher = t._stage2_teacher_partition(torch.randn_like(z))
    sliced = tuple(x[:, q:] for x in teacher)
    loss = t._position_loss(z, y, "<|delegate|> Let me check || 17 kg", [], partition=sliced, query_start=q)
    grad, = torch.autograd.grad(loss, z)
    pure, = torch.autograd.grad(F.cross_entropy(z[0], y[0]), z)
    torch.testing.assert_close(grad[:, :1], 0.25 * 7 * pure[:, :1])
    torch.testing.assert_close(grad[:, 1:q], 0.25 * 7 / (q - 1) * pure[:, 1:q])
    torch.testing.assert_close(grad[:, q:], 1.00 * 7 / (7 - q) * pure[:, q:])
    assert not t._stage2_use_teacher(dict(teacher_kl=True, transcript="17 kg"), "<|delegate|> Ask || 17 kg",
                                     use_replay=True, replay_system=t.SYSTEM_TRACK_B_AUDIO_NATIVE)
    for target in ("<|stay_silent|>", "<|wait|>"):
        value = t._position_loss(z, y, target, [], partition=teacher)
        torch.testing.assert_close(value, 0.75 * F.cross_entropy(z[0,:1], y[0,:1]) + 0.25 * F.cross_entropy(z[0,1:], y[0,1:]))
    spoken, = torch.autograd.grad(t._position_loss(z, y, "Yes", [], partition=teacher), z)
    torch.testing.assert_close(spoken[:, 0], 0.50 * 7 * pure[:, 0])
    cont = 0.15 * F.cross_entropy(z[0,1:], y[0,1:]) + 0.85 * t._stage2_remainder_kl(
        z[:, 1:], *(p[:, 1:] for p in teacher))
    torch.testing.assert_close(t._position_loss(z, y, "Yes", [], partition=teacher),
                               0.5 * (F.cross_entropy(z[0,:1], y[0,:1]) + cont))


def test_bridge_digit_penalty_is_local_to_bridge_and_separator():
    import torch
    from duplex_v2 import track_b_train as t

    class Tokens:
        all_special_ids = [5]

        def get_vocab(self):
            return {str(i): i for i in (0, 1, 2, 3, 4, 5, 8, 248077)}

        def decode(self, ids):
            return ["check", " £17", "||", "0", "三", "special9"][ids[0]]

    digits = t._digit_token_ids(Tokens(), 6, "cpu")
    assert digits.tolist() == [1, 3]
    z = torch.zeros(1, 5, 6)
    y = torch.tensor([[0, 0, 2, 1, 5]])
    def loss(x, ids):
        return t._position_loss(x, y, "<|delegate|> Check || £17", [],
                                query_start=3, digit_token_ids=ids)
    low = loss(z, digits)
    z[0, 1:3, 1] = 2.0
    z.requires_grad_()
    assert loss(z, digits) > low
    penalty = loss(z, digits) - loss(z, None)
    torch.testing.assert_close(penalty, t.bridge_digit_unlikelihood(z[0, 1:3], digits))
    grad, = torch.autograd.grad(penalty, z)
    assert (grad[0, 1:3, digits] > 0).all()
    assert not grad[0, 0].any() and not grad[0, 3:].any()


def test_delegate_separator_recovery_and_normal_latency():
    from duplex_v2.track_b_live import parse_track_b_action_detail, _stream_actions
    task = "Divide 38 pounds by 3"
    fallback = "I'll work that out for you."
    for body in (task + " ||", "|| " + task):
        raw = "<|delegate|> " + body
        assert parse_track_b_action_detail(raw) == ("delegate", fallback, task)
        wire = raw + "  <|im_end|>"
        expected = [("floor_action", "delegate"), ("text_delta", fallback), ("delegate_query", task)]
        assert list(_stream_actions(iter(wire))) == expected
        for i in range(len(wire) + 1):
            assert list(_stream_actions([wire[:i], wire[i:]])) == expected
    seen = []
    def pieces():
        for s in ("<|delegate|> Checking. |", "| ", "D", task[1:]):
            seen.append(s)
            yield s
    stream = _stream_actions(pieces())
    assert next(stream) == ("floor_action", "delegate")
    assert next(stream) == ("text_delta", "Checking.")
    assert seen[-1] == "D"
    assert list(stream) == [("delegate_query", task)]


def test_wave21_grpo_rewards_and_clipping():
    import torch
    from duplex_v2 import track_b_train as t
    wait = dict(thinker_target="<|wait|>")
    assert t.grpo_reward(wait, "<|wait|>", ended=True) == 1.8
    assert t.grpo_reward(wait, "<|wait|>", ended=False) == -0.6
    assert t.grpo_reward(wait, "<|wait|> yes", ended=True) == -0.6
    rec = dict(thinker_target="42", category="arithmetic", expected_answer="42")
    assert t.grpo_reward(rec, "42.", ended=True) == 2
    assert t.grpo_reward(rec, "<|delegate|>", ended=True) == -0.5
    rec = dict(thinker_target="<|delegate|> Check || 2 x 2 plus 3", transcript="2 x 2 plus 3")
    assert t.grpo_reward(rec, rec["thinker_target"], ended=True) == 2
    def reward(query):
        return t.grpo_reward(rec, "<|delegate|> Check || " + query, ended=True)
    assert [reward(x) for x in ("", "4", "2", "2 + 3", "2 x 2 plus 3")] == [-0.5, -0.2, 0.6, 1.0, 2.0]
    assert reward("2 x 2 plus 5") == reward("2 + 3 x 2") == 1.0
    assert reward("2 x 2 plus 3 plus 1") == 1.1
    for bad in ["<|delegate|> || 2 x 2 plus 3", "<|delegate|> Check 2 || 2 x 2 plus 3", "<|delegate|> A || B || C"]:
        assert t.grpo_reward(rec, bad, ended=True) == -0.5
    a = t.grpo_advantages(torch.tensor([-0.5, 1.5]))
    torch.testing.assert_close(a, torch.tensor([-1., 1.]) / 1.0001)
    assert not t.grpo_advantages(torch.ones(6)).any()
    z = torch.zeros(2, 2, 4, requires_grad=True)
    ids = torch.zeros(2, 2, dtype=torch.long)
    mask = torch.tensor([[True, False], [True, False]])
    loss, kl = t._grpo_objective(z, z.detach(), z.detach(), ids, mask, a, 1., 0.05)
    loss.backward()
    assert kl == 0 and z.grad[0,0,0] > 0 and z.grad[1,0,0] < 0
    assert not z.grad[:, 1].any()


def test_canonical_delegation_numbers_and_mutations():
    from duplex_v2 import track_b_train as t

    words = "twenty six tickets at £27 each minus eighty-one pounds shared by nine"
    digits = "26 tickets at 27 pounds each minus 81 pounds shared by 9"
    assert t._grpo_numbers(words) == t._grpo_numbers(digits) == ["26", "27", "81", "9"]
    assert t._grpo_numbers("three hundred and forty two, one thousand, $14.5, 15%, zero") == [
        "342", "1000", "14.5", "15", "0"]
    assert t._grpo_numbers("£38 38 pounds thirty eight pounds") == ["38"] * 3
    assert t._grpo_numbers("Twenty and six, fourteen point five, €1,000") == ["20", "6", "14.5", "1000"]
    assert t._grpo_numbers("someone alone, fives and hundreds") == []
    r = dict(thinker_target="<|delegate|> Check || 26 * 27", transcript="26 tickets at £27")
    def score(text):
        return t.grpo_reward(r, "<|delegate|> " + text, ended=True)
    assert score("I'll check those five tickets. || 26 * 27") == -0.5
    assert score("I'll work that out for you. || twenty six tickets at twenty seven pounds") == 2.0
    assert score("Check || twenty seven times twenty-six") == 0.8
    assert score("Check || 26 and 26 times 27") == 1.0
    assert score("Check || twenty six tickets at twenty eight pounds") < 2.0
    assert t.grpo_reward(dict(thinker_target="42", category="arithmetic", expected_answer="42"),
                         "43.", ended=True) == 0.2
    assert t._GRPO_MAX_NEW_TOKENS == 80


def test_word_and_digit_bridge_mass_rejects_leaks_only():
    import torch
    from duplex_v2 import track_b_train as t

    class Pieces:
        all_special_ids = [6]
        pieces = ["check", "5", " five", " TWENTY", "someone", "hundred", "special2", "thousand", "fives"]
        def get_vocab(self):
            return {v: i for i, v in enumerate(self.pieces)}
        def decode(self, ids):
            return self.pieces[ids[0]]
    ids = t._digit_token_ids(Pieces(), 9, "cpu")
    assert ids.tolist() == [1, 2, 3, 5, 7]
    z = torch.zeros(2, 9, requires_grad=True)
    base = t.bridge_digit_unlikelihood(z, ids)
    grad, = torch.autograd.grad(base, z)
    for idx in (1, 2):
        mutant = z.detach().clone()
        mutant[0, idx] = 3
        assert t.bridge_digit_unlikelihood(mutant, ids) > base and grad[0, idx] > 0
    assert grad[0, 4] < 0 and grad[0, 6] < 0


@pytest.mark.parametrize("scope,n", [("all", 70), ("full_attn", 40)])
def test_grpo_bundle_contract_rejects_wrong_topology(scope, n):
    from duplex_v2 import track_b_train as t
    names = [f"model.layers.{i}.self_attn.{k}_proj" for i in range(3, 40, 4) for k in "qkvo"]
    if n == 70:
        names.extend(f"model.layers.{i}.linear_attn.out_proj" for i in range(40) if i % 4 != 3)
    def bundle(ns):
        return dict(wrapped_modules=ns, lora_state_dict={f"{m}.lora_{x}": None for m in ns for x in "AB"})
    r = bundle(names)
    assert len(r["lora_state_dict"]) == 2 * n
    assert t._grpo_scope(r, freeze_projector=True) == scope
    assert t._grpo_scope(dict(r, lora_targets=scope), freeze_projector=True, requested=scope) == scope
    for mutated in (bundle(names[:-1]), bundle(names[:-1] + [names[0]]),
                    bundle(names[:-1] + ["model.layers.0.linear_attn.in_proj_qkv"]),
                    bundle(names[:-1] + ["model.layers.0.mlp.gate"]), dict(r, lora_state_dict={})):
        with pytest.raises(ValueError):
            t._grpo_scope(mutated, freeze_projector=True)
    with pytest.raises(ValueError):
        t._grpo_scope(r, freeze_projector=False)
    with pytest.raises(ValueError):
        t._grpo_scope(r, freeze_projector=True, requested="all" if n == 40 else "full_attn")


def test_coupled_steps_fail_closed_on_mutated_twins():
    import random
    from collections import Counter
    from duplex_v2 import track_b_train as t

    h = [dict(user_wav="arm.wav", assistant_text="<|stay_silent|>")]
    a = dict(history_pair="h", history_audio_turns=h, voice_id="v", provider="p")
    b = dict(pair_id="p", origin_episode="u", ch0_user_wav="x.wav")
    rows = [dict(a, regime="armed_question", thinker_target="<|stay_silent|>"),
            dict(a, regime="wake", thinker_target="Answer"),
            dict(b, regime="mid_utterance_wait", crop_ratio=0.5, thinker_target="<|wait|>"),
            dict(b, regime="full", thinker_target="Answer"),
            dict(regime="standalone", grpo_stratum="direct"), dict(regime="hard", grpo_stratum="hard")]
    steps = list(t._sft_twin_schedule(rows, random.Random(0), 2))
    assert {step[0]["regime"] for step in steps} == {"mid_utterance_wait", "armed_question"}
    assert all(list(s[:2]) in (rows[:2], rows[2:4]) and s[2] in rows[4:] for s in steps)
    policy = list(t._grpo_schedule(rows, random.Random(0), 200))
    assert Counter(k for k, _ in policy) == {k: 40 for k in ("armed", "wake", "pair", "hard", "direct")}
    for k, group in policy:
        if k in ("armed", "wake"):
            assert list(group) == rows[:2]
        elif k == "pair":
            assert list(group) == rows[2:4]
        else:
            assert len(group) == 1 and group[0]["grpo_stratum"] == k
    for i, change in [(1, dict(history_audio_turns=[])), (1, dict(voice_id="other")),
                      (1, dict(history_pair="orphan")), (1, dict(thinker_target="<|wait|>")),
                      (2, dict(crop_ratio=1)), (3, dict(ch0_user_wav="wrong.wav"))]:
        mutated = rows.copy()
        mutated[i] = dict(rows[i], **change)
        with pytest.raises(ValueError):
            next(t._sft_twin_schedule(mutated, random.Random(0), 1))
        with pytest.raises(ValueError):
            next(t._grpo_schedule(mutated, random.Random(0), 1))
    with pytest.raises(ValueError):
        t._counterfactual_pairs(rows + [rows[0]])


def test_grpo_rescue_only_for_all_failed_groups():
    import torch
    from duplex_v2 import track_b_train as t

    logits = torch.zeros(2, 3, requires_grad=True)
    def ce():
        return torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2]))
    for rewards in ([-0.6] * 6, [-0.2] * 5 + [0.0]):
        anchor = t._rescue_anchor(rewards, ce)
        grad, = torch.autograd.grad(anchor, logits)
        reference, = torch.autograd.grad(ce(), logits)
        torch.testing.assert_close(grad, 0.25 * reference)
        assert grad[0, 1] < 0 and grad[1, 2] < 0
    assert t._rescue_anchor([-0.6] * 5 + [0.2], lambda: pytest.fail("unexpected CE")) == 0.0


def test_w25_sharded_epochs_and_fractional_replay():
    import random
    from duplex_v2.track_b_train import _sft_twin_schedule

    def schedule(n, m, steps, **kwargs):
        rows = []
        for i in range(n):
            if i % 2:
                spec = dict(history_pair=str(i), history_audio_turns=[{"user_wav": "arm.wav"}],
                            voice_id="speaker", provider="p")
                a, b, token = "armed_question", "wake", "<|stay_silent|>"
            else:
                spec = dict(pair_id=str(i), ch0_user_wav=f"{i}.wav", origin_episode=str(i))
                a, b, token = "mid_utterance_wait", "full", "<|wait|>"
            rows += [dict(spec, i=i, regime=a, thinker_target=token, crop_ratio=.5),
                     dict(spec, i=i, regime=b, thinker_target="Answer")]
        rows += [dict(i=i, regime="hard") for i in range(m)]
        return list(_sft_twin_schedule(rows, random.Random(42), steps, **kwargs))

    for n, m in [(12, 36), (13, 37)]:
        batches = [schedule(n, m, 12, grad_accum=6, rank=r, world_size=4, replay_ratio=1/6)
                   for r in range(4)]
        pairs, singles = [], []
        for step in zip(*batches):
            for a, b, *others in step:
                assert a["i"] == b["i"]
                assert (a["regime"], b["regime"]) in {
                    ("armed_question", "wake"), ("mid_utterance_wait", "full")}
                assert len(others) == 3 and all(x["regime"] == "hard" for x in others)
                pairs.append(a["i"])
            singles.extend(x["i"] for slot in zip(*step) for x in slot if x["regime"] == "hard")
        for stream, size in [(pairs, n), (singles, m)]:
            for start in range(0, len(stream) - size + 1, size):
                assert sorted(stream[start:start+size]) == list(range(size))
        # Copying rank zero's shard onto rank one destroys coverage.
        assert len({b[0]["i"] for rank in [0, 0, 2, 3] for b in batches[rank][:3]}) < 12
    mixed = schedule(8, 24, 12, grad_accum=6, replay_ratio=.25)
    assert sum(6-len(step) for step in mixed) == 18
    assert {len(step) for step in mixed} == {4, 5}
    for kw in [dict(rank=-1), dict(rank=4, world_size=4), dict(grad_accum=3),
               dict(replay_ratio=.5), dict(replay_ratio=-.1)]:
        with pytest.raises(ValueError):
            schedule(8, 24, 2, **kw)


def test_w25_delegate_control_mutations_and_chunking():
    from duplex_v2.track_b_live import parse_track_b_action_detail, _stream_actions
    fallback = "I'll work that out for you."
    query = "18 times 47"
    for body, expected in [
        (fallback + " <|delegate|> I'll calculate the tickets || " + query, fallback),
        ("I'll check. Ignore this. <|delegate|> 18 tickets || " + query, "I'll check."),
        ("Five tickets <|wait|> || " + query, fallback),
        ("Check. <|backchannel|> || discard || <|stay_silent|> " + query + "<|wait|>", "Check."),
        ("<|wait|> 18 || " + query, fallback),
    ]:
        wire = "<|delegate|> " + body
        assert parse_track_b_action_detail(wire) == ("delegate", expected, query)
        for parts in [list(wire)] + [[wire[:i], wire[i:]] for i in range(len(wire)+1)]:
            events = list(_stream_actions(parts))
            assert events == [("floor_action", "delegate"), ("text_delta", expected),
                              ("delegate_query", query)]
            assert all("||" not in value and "<|" not in value for _, value in events)


def test_w25_partition_rejects_mutated_provenance():
    from duplex_v2.track_b_train import validate_duplex_partition
    r = dict(ch0_user_wav="a", transcript="Alpha", cue="Maple", category="uk_entity",
             answer="AB 24", thinker_target="AB 24", voice_id="voice-a", session_id="a1")
    held = dict(r, ch0_user_wav="b", transcript="Beta", cue="Rose", answer="CD 25",
                voice_id="voice-b", session_id="b1")

    def check(row):
        return validate_duplex_partition([r], [row], digest=lambda p: p.lower(),
                                         canonical=str.lower, entity=lambda s: s.replace(" ", ""))

    assert not any(check(held).values())
    for mutation in [dict(history_audio_turns=[dict(user_wav="A")]), dict(cue="MAPLE"),
                     dict(teacher_transcript="alpha"), dict(answer="AB24"), dict(session_id="a1"),
                     dict(voice_id="voice-a"), dict(mic_voice="voice-a"), dict(ch0_user_wav=""),
                     dict(source="Qwen3-TTS"), dict(history_audio_turns=[dict(user_wav="qwen.wav")])]:
        with pytest.raises(ValueError):
            check(dict(held, **mutation))


def _assert_w25_scale(data, sources, audit):
    """Check the builder receipts independently of the training sampler."""
    r = data["regimes"]
    assert data["seed"] == 20261228 and data["rows"] == sum(r.values())
    assert data["replay"] == 1200 and data["unique_wakes"] >= 380 and data["unique_hard"] >= 360
    assert data["joined_wavs"] == data["spoken_qa_v1_in_armed_or_wake"] == data["qwen3_tts_rows"] == 0
    assert not any(data["overlap"].values()) and not any(data["quarantine_and_v20_overlap"].values())
    assert r["standalone"] >= 540 and r["hard"] >= 420 and r["arm"] >= 360
    assert r["armed_room"] == r["post_wake"] == 96
    assert r["noise_ignore"] == 300 and r["backchannel_overlay"] == 60
    assert r["mid_utterance_wait"] == r["full"] == 480
    assert audit["train_modes"] == {"early": 240, "late": 240} and audit["max_tail_ms"] <= 20
    assert audit["val_modes"] == {"early": 16, "late": 16}
    assert audit["v26_wake_depths"] == {"3": 24} and audit["v26_room_count"] == 16
    assert data["validation"] == dict(arm=24, distractor=48, wake=24, hard=32,
                                      mid_utterance_wait=32, full=32, standalone=48)
    assert r["wake"] == r["armed_question"] == audit["history_keys"] == sum(data["history_lengths"].values())
    assert all(data["history_lengths"][str(i)] >= 180 for i in (1, 2, 3))
    assert sum(x["wake"] for x in data["history_balance"].values()) == r["wake"]
    for provider, floor in [("elevenlabs", 420), ("gpt_live", 80), ("simba_duet", 40)]:
        counts = data["history_balance"][provider]
        assert counts["wake"] == counts["armed_question"] >= floor
    train, held = sources["train"], sources["validation"]
    assert len(set(train["voices"])) >= 18 and len(set(held["voices"])) == 4
    assert set(train["voices"]).isdisjoint(held["voices"])
    assert train["eleven_cues"] >= 180 and len(train["gpt_live_assistant"]) >= 6
    assert audit["templates"]["elevenlabs"] >= 12 and audit["templates"]["gpt_live"] >= 10
    assert data["fresh_trajectories"]["elevenlabs"] == 220
    assert data["fresh_trajectories"]["gpt_live"] >= 65 and data["fresh_trajectories"]["simba_duet"] >= 45
    assert audit["hard_operands"]["elevenlabs"]["4"] >= 160
    assert sum(audit["hard_operands"]["gpt_live"].get(n, 0) for n in ("4", "5")) >= 30
    assert train["direct"] == {"arithmetic": 60, "general_qa": 60}
    assert held["direct"] == {"arithmetic": 16, "general_qa": 16, "uk_entity": 16}


def test_w25_scale_receipt_mutations():
    from copy import deepcopy

    path = Path(__file__).resolve().parents[1] / "docs" / "TRACK-A-VS-TRACK-B-WAVE25-PROMOTION-2026-12-19.json"
    report = json.loads(path.read_text())
    args = [report[k] for k in ("data", "sources", "dataset_audit")]
    _assert_w25_scale(*args)
    for index, fields, bad in [
        (0, "rows", 0), (0, "seed", 0), (0, "replay", 1199), (0, "unique_wakes", 379),
        (0, "unique_hard", 359), (0, "joined_wavs", 1), (0, "spoken_qa_v1_in_armed_or_wake", 1),
        (0, "qwen3_tts_rows", 1), (0, "overlap.voice", 1), (0, "quarantine_and_v20_overlap.wav", 1),
        (0, "validation.distractor", 47), (0, "history_balance.simba_duet.armed_question", 0),
        (0, "history_lengths.2", 179), (0, "fresh_trajectories.gpt_live", 64),
        (0, "fresh_trajectories.elevenlabs", 219), (0, "fresh_trajectories.simba_duet", 44),
        (1, "train.eleven_cues", 179), (1, "train.gpt_live_assistant", {}),
        (1, "train.voices", []), (1, "validation.voices", args[1]["train"]["voices"][:4]),
        (1, "train.direct.arithmetic", 59), (1, "validation.direct.uk_entity", 15),
        (2, "history_keys", 0), (2, "v26_room_count", 15), (2, "v26_wake_depths", {"2": 24}),
        (2, "train_modes.late", 239), (2, "val_modes.early", 17), (2, "max_tail_ms", 21),
        (2, "templates.elevenlabs", 11), (2, "templates.gpt_live", 9),
        (2, "hard_operands.elevenlabs.4", 159), (2, "hard_operands.gpt_live", {"3": 52}),
    ]:
        mutated = deepcopy(args)
        node = mutated[index]
        *parents, key = fields.split(".")
        for name in parents:
            node = node[name]
        node[key] = bad
        with pytest.raises(AssertionError):
            _assert_w25_scale(*mutated)
    for regime in args[0]["regimes"]:
        mutated = deepcopy(args)
        mutated[0]["rows"] -= mutated[0]["regimes"][regime]
        mutated[0]["regimes"][regime] = 0
        with pytest.raises(AssertionError):
            _assert_w25_scale(*mutated)


def test_w26_warm_start_integrity_and_frozen_update():
    import torch
    from duplex_v2 import track_b_train as t

    names = [f"layers.{i}.self_attn.{k}_proj" for i in range(3, 40, 4) for k in "qkvo"]
    names += [f"layers.{i}.linear_attn.out_proj" for i in range(40) if i % 4 != 3]
    weights = {f"{n}.lora_{k}": torch.full((2, 2), float(i + 1))
               for i, n in enumerate(names) for k in "AB"}
    params = {k: torch.nn.Parameter(torch.zeros_like(v)) for k, v in weights.items()}

    class Core:
        def named_parameters(self):
            return params.items()

    class Rows:
        def __init__(self):
            self.action_delta = torch.nn.Parameter(torch.zeros(4, 2))

        def restore(self, rows):
            self.action_delta.copy_(rows - 1)

    emb, head = Rows(), Rows()
    proj = torch.nn.Linear(2, 2)
    groups = t._stage2_groups(proj, list(params.values()), [emb.action_delta, head.action_delta], 0.01)
    pin = {k: p.clone() for k, p in proj.state_dict().items()}
    rows = dict(embed_tokens=torch.ones(4, 2) * 2, lm_head=torch.ones(4, 2) * 3)
    bundle = dict(wrapped_modules=names, lora_state_dict=weights, lora_rank=32,
                  action_rows=rows, projector_state_dict=pin, lora_targets="all")

    def restore(init, frozen=True):
        t._restore_stage2_init(init, Core(), emb, head, proj, names,
                               freeze_projector=frozen, lora_rank=32, lora_targets="all")

    for mutated in (dict(lora_rank=16), dict(lora_targets="full_attn"),
                    dict(lora_state_dict={}), dict(action_rows=dict(rows, lm_head=torch.ones(1, 2)))):
        with pytest.raises(ValueError):
            restore(dict(bundle, **mutated))
    with pytest.raises(ValueError):
        restore(bundle, False)
    with pytest.raises(AssertionError):
        restore(dict(bundle, projector_state_dict=dict(pin, weight=pin["weight"] + 0.001)))
    restore(bundle)
    assert all(torch.equal(params[k], w) for k, w in weights.items())
    assert torch.equal(emb.action_delta + 1, rows["embed_tokens"])
    assert torch.equal(head.action_delta + 1, rows["lm_head"])
    opt = torch.optim.AdamW(groups)
    sum(p.sum() for group in groups for p in group["params"]).backward()
    opt.step()
    assert not torch.equal(emb.action_delta + 1, rows["embed_tokens"])
    assert t._projector_drift(proj, pin, True)["l2"] == 0.0


def test_w26_armed_gradient_and_reward(monkeypatch):
    import torch
    from duplex_v2 import track_b_train as t

    monkeypatch.setattr(t, "TRACK_B_ACTION_TOKEN_IDS", (2, 3, 4, 5))
    z = torch.zeros(1, 2, 7, requires_grad=True)

    def grad(text, token, armed):
        loss = t._position_loss(z, torch.tensor([[token, 6]]), text, [0, 3], armed_silence=armed)
        return torch.autograd.grad(loss, z)[0][0]

    silent = "<|stay_silent|>"
    old, new = (grad(silent, 4, flag) for flag in (False, True))
    assert new[0, 4] < old[0, 4] < 0
    for token in (0, 1, 3):
        assert new[0, token] > old[0, token] > 0
    assert torch.equal(old[1], new[1])
    for target, token in [("<|wait|>", 2), ("Answer.", 1)]:
        assert torch.equal(grad(target, token, False), grad(target, token, True))
    r = dict(thinker_target=silent, history_audio_turns=[{"user_wav": "arm.wav"}])
    assert t.grpo_reward(r, silent, ended=True) == 1.8
    assert t.grpo_reward(r, silent, ended=False) == -1.0
    for leak in ("Hello", "<|backchannel|>", "<|wait|>", "<|delegate|>"):
        assert t.grpo_reward(r, leak, ended=True) == -1.0
        assert t.grpo_reward(dict(r, history_audio_turns=[]), leak, ended=True) == -0.6
    assert t.grpo_reward(dict(r, thinker_target="<|wait|>"), "Hello", ended=True) == -0.6


def test_w26_hard_armed_schedule_preserves_wake_pool():
    import random
    from duplex_v2 import track_b_train as t

    rows = [dict(grpo_stratum="direct"), dict(grpo_stratum="hard")]
    for regime, ratio, target in [("mid_utterance_wait", 0.5, "<|wait|>"), ("full", 1, "Answer")]:
        rows.append(dict(pair_id="p", ch0_user_wav="a", regime=regime, crop_ratio=ratio, thinker_target=target))
    for i, change in enumerate([{}, {"hard_armed": True}, {"category": "general_qa"},
                                {"category": "uk_entity"}, {"transcript": "Briefly, how far?"},
                                {"transcript": "Repeat my booking code"}, {"history_audio_turns": [{}]}]):
        base = dict(history_pair=str(i), history_audio_turns=[{}, {}])
        base.update(change)
        rows.extend([dict(base, regime="armed_question", thinker_target="<|stay_silent|>"),
                     dict(base, regime="wake", thinker_target="Answer")])
    schedule = list(t._grpo_schedule(rows, random.Random(29), 240))
    for key, expected in [("armed", set("123456")), ("wake", set("0123456"))]:
        assert {pair[0]["history_pair"] for k, pair in schedule if k == key} == expected
    assert any(k == "armed" for k, _ in t._grpo_schedule(rows[:6], random.Random(2), 5))


def test_w27_epoch_isolation_exhaustive():
    from itertools import product
    from duplex_v2.live import _speech_is_current

    # Old and current S1/S2 frames, across pending, rejected and confirmed probes.
    for epoch, rev, continuing, paused in product(range(3), (None, 0, 1), (None, 7), (None, 7, 8)):
        for capture, recording, preserved in [(1, False, None), (2, True, 1),
                                               (2, False, 1), (2, True, None), (2, False, None)]:
            accepted = _speech_is_current(epoch, rev, continuing, capture, 1,
                                          recording, preserved, paused)
            allowed = {capture} if not recording else set()
            if preserved is not None:
                allowed.add(preserved)
            if continuing is not None:
                allowed = {capture} if recording and paused == continuing else set()
            assert accepted == (epoch in allowed and rev != 0)
    for revision in (None, 1):
        assert _speech_is_current(1, revision, None, 2, 1, True, 1, None)
        assert not _speech_is_current(1, revision, None, 2, 1, True, None, None)


def test_w27_stream_partition_equivalence_and_no_handoff_leak():
    import random
    from duplex_v2.track_b_live import (_stream_actions, parse_track_b_action_detail,
                                         _strip_delegate_meta_prefix)
    from duplex_v2.track_b_train import _grpo_numbers
    from duplex_v2.providers import _clean_spoken_worker_reply
    rng = random.Random(20261230)
    question = "Add 44 and 58, then multiply by 53."
    cases = ["Hello.", "<|wait|> Ignore", "<|stay_silent|>", "[stayed silent]",
             "<|backchannel|> Mm.", "Hello. || private", "Hi <|delegate|> hidden",
             "<|backchannel|> Mm. <|wait|>", "<|delegate|> Divide 38 pounds by 3 ||"]
    for lead in ("Please delegate.", "Delegate this calculation:", "Please hand this off",
                 "Hand this off to the background model;", "Pass this to the background worker",
                 "Use the background model to"):
        task = lead + " " + question
        assert _strip_delegate_meta_prefix(task) == question
        assert _strip_delegate_meta_prefix(lead) == lead
        for bridge in ("Checking.", "Five tickets", "Check 44", "Checking. <|delegate|> Again"):
            cases.append(f"<|delegate|> {bridge} || {task}")
    assert _strip_delegate_meta_prefix("Use the background model to calculate 17 times 39.") == "Calculate 17 times 39."
    assert _strip_delegate_meta_prefix("Please delegate 42") == "42"
    for lead in ("I'll handle it myself:", "I'll hand this off:", "I will hand this off.",
                 "Handing this off:", "Delegating:"):
        assert _clean_spoken_worker_reply(lead + " Done.") == "Done."
        assert _clean_spoken_worker_reply(lead) == lead
    count = 0
    for raw in cases:
        expected = parse_track_b_action_detail(raw)
        wire = raw + "<|im_end|>"
        splits = [[i] for i in range(len(wire)+1)] + [list(range(len(wire)))]
        splits += [sorted(rng.sample(range(len(wire)), 6)) for _ in range(25)]
        for cuts in splits:
            parts = [wire[a:b] for a, b in zip([0]+cuts, cuts+[len(wire)])]
            events = list(_stream_actions(parts))
            floor, = [v for k, v in events if k == "floor_action"]
            speech = "".join(v for k, v in events if k == "text_delta").strip()
            query, = [v for k, v in events if k == "delegate_query"] or [None]
            assert (floor, speech, query) == expected
            assert "|" not in speech and "<" not in speech
            if floor == "delegate":
                assert not _grpo_numbers(speech)
                assert _grpo_numbers(query) == _grpo_numbers(raw.split("||")[-1] or raw)
            count += 1
    assert count >= 500


def test_w27_promoted_bundle_pin(tmp_path):
    from duplex_v2.launch import CONFIG, verify_promoted_track_b_pin
    pin = CONFIG["track_b_milestone2"]
    assert pin["bundle_sha256"] == "949a7e28e15f5361be67247412d2ee5e70aa10cb9958d2559edd9e9a9fe90cbe"
    assert pin["ear_bridge_sha256"] == "bdfeff0f2f940284f89cf9b6b71d891386709e7f5fe3f0785623eb139ca56afb"
    assert (pin["candidate"], pin["sft_step"], pin["warm_start_step"]) == ("s2v24", 135, 1050)
    assert pin["action_token_ids"] == list(range(248077, 248081))
    assert (pin["lora_modules"], pin["lora_rank"], pin["lora_targets"]) == (70, 32, "all")
    adapter = tmp_path / "synthetic.bundle"
    adapter.write_bytes(b"fixture")
    digest = sha256(b"fixture").hexdigest()
    assert verify_promoted_track_b_pin(adapter, digest) == digest
    with pytest.raises(ValueError, match="mismatch"):
        verify_promoted_track_b_pin(adapter)
    adapter.write_bytes(b"fixturE")
    with pytest.raises(ValueError, match="mismatch"):
        verify_promoted_track_b_pin(adapter, digest)


def test_w27_seal_integrity():
    from duplex_v2.launch import CONFIG
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/TRACK-A-VS-TRACK-B-WAVE27-SEAL-2026-12-19.json"
    assert sha256(path.read_bytes()).hexdigest() == "cb83a4f0e6f0d68950273b6d889408cfcc1eab50ebe711cdc4463b40a0c7a22d"
    seal = json.loads(path.read_text())
    assert seal["track_b_milestone2"] == CONFIG["track_b_milestone2"]
    assert seal["offline"]["gates_passed"] == len(seal["offline"]["results"]) == 12
    assert seal["live_all_targets_met"] is False
    assert seal["timing_and_leaks"]["2"]["wire_matches"] == 40
    assert len(seal["blind"]["cases"]) == 12
