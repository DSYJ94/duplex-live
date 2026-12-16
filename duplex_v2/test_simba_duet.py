"""Offline CPU unit tests for duplex_v2.simba_duet."""

import base64
import io
import json
import struct
import wave

import pytest

from duplex_v2.simba_duet import (
    build_pilot_roster,
    compiled_turn_count,
    filter_english_voices,
    render_batch,
    split_stereo_wav,
    tokenize_turn_words,
    validate_duet_request,
    word_index_anchor,
)


def _make_stereo_wav(frames: int = 2400, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        interleaved = []
        for i in range(frames):
            interleaved.append((i * 17) % 1000)
            interleaved.append(-(i * 13) % 1000)
        wav.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved))
    return buf.getvalue()


def test_tokenize_and_word_index_anchor_matches_section_34():
    line = "So I think we should— [Clears Throat] wait! Let's think again."
    words = tokenize_turn_words(line)
    assert words[0] == "so"
    assert words[5] == "[clears throat]"
    assert words[6] == "wait"
    assert word_index_anchor(line, "I think we should") == {"word": 1}
    assert word_index_anchor(line, "[Clears Throat]") == {"word": 5}
    with pytest.raises(ValueError, match="ambiguous"):
        word_index_anchor(line, "think")
    with pytest.raises(ValueError, match="does not occur"):
        word_index_anchor(line, "nonexistent phrase")


def test_validate_duet_request_enforces_schema_and_limits():
    base = {
        "speakers": [{"id": "user", "voice_id": "alec"}, {"id": "assistant", "voice_id": "amy"}],
        "turns": [
            {"speaker": "user", "text": "Hello there, how are you?"},
            {"speaker": "assistant", "text": "Very well, thank you."},
        ],
    }
    stats = validate_duet_request(base)
    assert stats["compiled_turns"] == 2

    # Unknown top-level key rejected
    with pytest.raises(ValueError, match="Unknown top-level keys"):
        validate_duet_request({**base, "model": "simba-duet-1.0"})

    # [mhm] disallowed in regular turn or wait=True overlay
    with pytest.raises(ValueError, match="\\[mhm\\]"):
        validate_duet_request({
            **base,
            "turns": [
                {"speaker": "user", "text": "[mhm]"},
                {"speaker": "assistant", "text": "Okay."},
            ],
        })
    with pytest.raises(ValueError, match="\\[mhm\\]"):
        validate_duet_request({
            **base,
            "turns": [
                {
                    "speaker": "user",
                    "text": "I walked to the office this morning.",
                    "overlays": [{"speaker": "assistant", "text": "[mhm]", "at": "office", "wait": True}],
                },
                {"speaker": "assistant", "text": "Okay."},
            ],
        })

    # Compiled turn cap > 32 rejected (17 simultaneous = 34 compiled turns)
    sim_turns = [{"simultaneous": [{"speaker": "user", "text": "Hi"}, {"speaker": "assistant", "text": "Hey"}]} for _ in range(17)]
    assert compiled_turn_count(sim_turns) == 34
    with pytest.raises(ValueError, match="Compiled turns"):
        validate_duet_request({**base, "turns": sim_turns})


def test_split_stereo_wav_and_pilot_roster():
    stereo = _make_stereo_wav(frames=480)
    ch0, ch1, stats = split_stereo_wav(stereo)
    assert stats["sample_rate_hz"] == 24000
    assert stats["frames"] == 480
    with wave.open(io.BytesIO(ch0), "rb") as w0, wave.open(io.BytesIO(ch1), "rb") as w1:
        assert w0.getnchannels() == 1 and w0.getnframes() == 480
        assert w1.getnchannels() == 1 and w1.getnframes() == 480

    roster = build_pilot_roster(["alec", "oliver"], "charlotte_gb")
    assert len(roster) == 12
    assert sum(ep["total_chars"] for ep in roster) < 5000


def test_filter_english_voices_and_render_batch_resumable(tmp_path):
    voices = [
        {"id": "a", "display_name": "Alec", "gender": "male", "type": "shared", "locale": "en-GB", "tags": ["accent:british"]},
        {"id": "b", "display_name": "Henry", "gender": "male", "type": "shared", "locale": "en-US", "tags": []},
        {"id": "c", "display_name": "Aadhya", "gender": "female", "type": "shared", "locale": "te-IN", "tags": []},
    ]
    assert [v["id"] for v in filter_english_voices(voices, british_only=True)] == ["a"]
    assert [v["id"] for v in filter_english_voices(voices, british_only=False)] == ["a", "b"]

    roster = build_pilot_roster(["a"], "a_assist")[:2]
    with pytest.raises(ValueError, match="exceeds max_chars"):
        render_batch(roster, tmp_path / "over", "fake-key", max_chars=10)

    calls = []
    stereo_b64 = base64.b64encode(_make_stereo_wav(frames=240)).decode("ascii")

    class FakeResp:
        headers = {"Speechify-Request-Id": "req-123"}

        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps({
                "audio_data": stereo_b64,
                "audio_format": "wav",
                "finish_reason": "complete",
                "billable_characters_count": 50,
                "metadata": {
                    "audio_duration_ms": 100,
                    "warnings": [],
                    "segments": [],
                    "marks": [],
                    "text": "ok",
                },
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_opener(req, timeout=300):
        calls.append(req.headers.get("Idempotency-key"))
        return FakeResp(req.data)

    out_dir = tmp_path / "batch"
    summary1 = render_batch(roster, out_dir, "fake-key", max_chars=5000, opener=fake_opener)
    assert summary1["episodes"] == 2
    assert len(calls) == 2
    assert (out_dir / "provenance.json").is_file()
    prov = json.loads((out_dir / "provenance.json").read_text())
    assert prov["provenance_class"] == "closed-content"
    assert (out_dir / "ch0_user" / f"{roster[0]['episode_id']}.wav").is_file()

    # Resume should skip already-sealed receipts
    summary2 = render_batch(roster, out_dir, "fake-key", max_chars=5000, opener=fake_opener)
    assert summary2["episodes"] == 2
    assert len(calls) == 2


def test_build_scale_roster_multi_regime_and_dry_run_cli(tmp_path):
    from duplex_v2.simba_duet import build_scale_roster, main as simba_main

    roster = build_scale_roster(["alec", "henry", "oliver"], "beatrice_32", batch_id="b01", max_chars=16500)
    assert len(roster) == 62
    regimes = {ep["regime"] for ep in roster}
    assert regimes == {
        "hesitation_vs_end",
        "backchannel_overlay",
        "barge_in_redirect",
        "talk_through_resistance",
        "simultaneous_collision",
        "async_s2_pending_chatter",
        "spelled_identifiers",
        "fast_arithmetic_and_clarification",
    }
    assert sum(ep["total_chars"] for ep in roster) <= 16500

    capped = build_scale_roster(["alec"], "beatrice_32", max_chars=1200)
    assert 0 < len(capped) < 62
    assert sum(ep["total_chars"] for ep in capped) <= 1200

    out_dir = tmp_path / "scale_dry"
    assert simba_main(["scale", "--out", str(out_dir), "--max-chars", "16500", "--dry-run"]) == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["dry_run"] is True
    assert summary["episodes"] == 62


def test_build_batch02_roster_covers_wake_cues_and_noise():
    from duplex_v2.simba_duet import build_batch02_roster

    roster = build_batch02_roster(["alec", "henry"], "beatrice_32", max_chars=10000)
    assert len(roster) == 48
    assert {ep["regime"] for ep in roster} == {
        "conditional_silence_and_wake_cue",
        "non_speech_noise_and_false_barge",
        "deep_multi_turn_conversations",
        "spelled_identifiers_and_numbers",
    }
    assert sum(ep["total_chars"] for ep in roster) <= 10000


def test_build_batch03_roster_covers_barge_and_resistance():
    from duplex_v2.simba_duet import build_batch03_roster

    roster = build_batch03_roster(["alec", "henry", "oliver"], "beatrice_32", max_chars=16500)
    assert len(roster) == 50
    assert {ep["regime"] for ep in roster} == {
        "barge_in_redirect",
        "talk_through_resistance",
        "conditional_silence_and_wake_cue",
        "spelled_identifiers_and_numbers",
        "deep_multi_turn_conversations",
    }
    assert sum(ep["total_chars"] for ep in roster) <= 16500
