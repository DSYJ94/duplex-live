"""Authorized ADR-0003 Amendment A (closed-content) GPT-Live & ElevenLabs synthetic episode generator."""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
from typing import Any
from uuid import uuid4
import wave


GPT_LIVE_ENDPOINT = "wss://api.openai.com/v1/live/sessions"
ELEVENLABS_VOICES_ENDPOINT = "https://api.elevenlabs.io/v1/voices"
SAMPLE_RATE_HZ = 24_000
FRAME_SAMPLES = 480  # 20 ms at 24 kHz
FRAME_BYTES = FRAME_SAMPLES * 2
COST_PER_ACTIVE_MINUTE_USD = 0.05


@dataclass(frozen=True)
class SyntheticEpisodeSpec:
    """Specification for a GPT-Live or ElevenLabs multi-voice duplex training episode."""

    episode_id: str
    regime: str
    turns: tuple[dict[str, str], ...]
    voice: str = "marin"
    model: str = "gpt-live-1.1"
    provenance_class: str = "closed-content"
    barge_in: bool = False


def build_default_specs() -> list[SyntheticEpisodeSpec]:
    """Return a starter set of conditional-silence, noise-barge, and natural-duplex specs."""
    return [
        SyntheticEpisodeSpec(
            episode_id="gptlive-001-wake-geronimo",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Stay silent until I say Geronimo."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Just testing my microphone, ignore this."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Geronimo, what is twenty-five times four?"},
                {"role": "assistant", "text": "Twenty-five times four is one hundred."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="gptlive-002-noise-hold",
            regime="non_speech_noise_and_false_barge",
            turns=(
                {"role": "user", "text": "What is the train time from Paddington to Oxford?"},
                {"role": "assistant", "text": "Trains from Paddington to Oxford run every thirty minutes."},
            ),
        ),
    ]


def build_elevenlabs_batch_specs() -> list[SyntheticEpisodeSpec]:
    """Return 24 multi-turn closed-content episodes across 5 duplex regimes (<= 12,000 chars)."""
    specs: list[SyntheticEpisodeSpec] = [
        # 1. Conditional silence & wake keywords (6 episodes)
        SyntheticEpisodeSpec(
            episode_id="el-001-wake-geronimo",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Stay silent until I say Geronimo."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Just checking the microphone levels in the room."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Geronimo, what is the square root of one hundred and forty-four?"},
                {"role": "assistant", "text": "The square root of one hundred and forty-four is twelve."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-002-wake-bluebell",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Keep quiet until you hear the word Bluebell."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Excuse me, let me grab my notebook first."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Bluebell, remind me what three times eighteen equals."},
                {"role": "assistant", "text": "Three times eighteen is fifty-four."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-003-wake-meridian",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Do not respond until I say Meridian."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Testing one two three, ignoring background chat."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Meridian, summarise the weather outlook for Bristol today."},
                {"role": "assistant", "text": "Bristol looks bright this morning with light coastal breeze later."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-004-wake-compass",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Stay completely silent until I say Compass."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Hold on, someone is at the door."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Compass, how many minutes are in three and a half hours?"},
                {"role": "assistant", "text": "There are two hundred and ten minutes in three and a half hours."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-005-wake-lantern",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Please hold your reply until I say Lantern."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Okay, just reading through my notes quietly."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Lantern, convert forty-five pounds into pence."},
                {"role": "assistant", "text": "Forty-five pounds is four thousand five hundred pence."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-006-wake-amber",
            regime="conditional_silence_and_wake_cue",
            turns=(
                {"role": "user", "text": "Say nothing at all until I say Amber."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Right, I am sorting out these receipts on my desk."},
                {"role": "assistant", "text": "[stayed silent]"},
                {"role": "user", "text": "Amber, what is ninety-six divided by eight?"},
                {"role": "assistant", "text": "Ninety-six divided by eight is twelve."},
            ),
        ),
        # 2. Spelled identifiers & numbers (5 episodes)
        SyntheticEpisodeSpec(
            episode_id="el-007-postcode-sw1a",
            regime="spelled_identifiers_and_numbers",
            turns=(
                {"role": "user", "text": "Read back postcode S W one A two A A and booking ref K seven M nine."},
                {"role": "assistant", "text": "That is S W one A, two A A, and booking reference K seven M nine."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-008-postcode-ec2r",
            regime="spelled_identifiers_and_numbers",
            turns=(
                {"role": "user", "text": "Please confirm parcel code E C two R eight A H for sixteen October."},
                {"role": "assistant", "text": "Confirmed, parcel code E C two R, eight A H, scheduled for sixteen October."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-009-rail-ref",
            regime="spelled_identifiers_and_numbers",
            turns=(
                {"role": "user", "text": "My rail ticket code is B four T eight Q and the fare was thirty-four pounds fifty."},
                {"role": "assistant", "text": "Got it, ticket B four T eight Q at thirty-four pounds fifty."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-010-phone-uk",
            regime="spelled_identifiers_and_numbers",
            turns=(
                {"role": "user", "text": "Note down callback number zero seven seven zero zero, nine zero zero, four one two."},
                {"role": "assistant", "text": "I have noted zero seven seven zero zero, nine zero zero, four one two."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-011-iban-check",
            regime="spelled_identifiers_and_numbers",
            turns=(
                {"role": "user", "text": "Verify invoice G B nine two B A R C, ending seven four one zero."},
                {"role": "assistant", "text": "Verified invoice G B nine two B A R C ending in seven four one zero."},
            ),
        ),
        # 3. Emotional, hesitant, or rushed prosody (4 episodes)
        SyntheticEpisodeSpec(
            episode_id="el-012-rushed-gate",
            regime="prosody_emotional_and_rushed",
            turns=(
                {"role": "user", "text": "Quickly, I am running for the train, which platform does the Leeds service leave from?"},
                {"role": "assistant", "text": "Head straight to platform four, boarding closes in two minutes."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-013-hesitant-order",
            regime="prosody_emotional_and_rushed",
            turns=(
                {"role": "user", "text": "Um... wait a second... I think I want to switch my booking to Friday instead."},
                {"role": "assistant", "text": "Take your time. Whenever you are ready, I can move it to Friday."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-014-urgent-stop",
            regime="prosody_emotional_and_rushed",
            barge_in=True,
            turns=(
                {"role": "user", "text": "List five major rivers in England starting with the Thames."},
                {"role": "assistant", "text": "The Thames, the Severn, the Trent, the Great Ouse, and the Wye."},
                {"role": "user", "text": "Stop right there, just give me the longest one."},
                {"role": "assistant", "text": "The Severn is the longest river in Great Britain."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-015-quiet-whisper",
            regime="prosody_emotional_and_rushed",
            turns=(
                {"role": "user", "text": "Sorry to talk quietly, everyone is asleep. What time is sunrise tomorrow?"},
                {"role": "assistant", "text": "Sunrise tomorrow is at seven forty-eight in the morning."},
            ),
        ),
        # 4. Non-speech noise & false barge-in (4 episodes)
        SyntheticEpisodeSpec(
            episode_id="el-016-noise-hold-rail",
            regime="non_speech_noise_and_false_barge",
            turns=(
                {"role": "user", "text": "Tell me the direct trains from Paddington to Oxford this evening."},
                {"role": "assistant", "text": "Direct trains from Paddington to Oxford run every thirty minutes until eleven."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-017-noise-hold-recipe",
            regime="non_speech_noise_and_false_barge",
            turns=(
                {"role": "user", "text": "Walk me through the steps to brew loose leaf Earl Grey tea properly."},
                {"role": "assistant", "text": "Warm the pot, add one spoon per cup, pour freshly boiled water, and steep three minutes."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-018-noise-hold-brief",
            regime="non_speech_noise_and_false_barge",
            turns=(
                {"role": "user", "text": "Give me a quick recap of the morning agenda while I walk to the station."},
                {"role": "assistant", "text": "You have stand-up at nine, design review at ten-thirty, and lunch with Priya at one."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-019-noise-hold-barge",
            regime="non_speech_noise_and_false_barge",
            barge_in=True,
            turns=(
                {"role": "user", "text": "Explain how British bank holidays work across England and Scotland."},
                {"role": "assistant", "text": "England and Wales share eight standard bank holidays each year, while Scotland adds Saint Andrew's Day."},
                {"role": "user", "text": "Actually just tell me the next one in May."},
                {"role": "assistant", "text": "The early May bank holiday falls on the first Monday of May."},
            ),
        ),
        # 5. Natural British delegation & multi-turn chat (5 episodes)
        SyntheticEpisodeSpec(
            episode_id="el-020-natural-lookup",
            regime="natural_british_delegation_and_chat",
            turns=(
                {"role": "user", "text": "Could you check the status of the Cedar Beacon inspection?"},
                {"role": "assistant", "text": "I am checking Cedar Beacon for you now. Give me just a moment."},
                {"role": "user", "text": "While you check that, what is fourteen plus twenty-nine?"},
                {"role": "assistant", "text": "Fourteen plus twenty-nine is forty-three."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-021-natural-redirect",
            regime="natural_british_delegation_and_chat",
            barge_in=True,
            turns=(
                {"role": "user", "text": "Look up the inspection code for Larch Wharf please."},
                {"role": "assistant", "text": "Sure, pulling up Larch Wharf now."},
                {"role": "user", "text": "Wait, switch that to Fern Exchange instead."},
                {"role": "assistant", "text": "No problem, I have switched over to Fern Exchange."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-022-natural-cancel",
            regime="natural_british_delegation_and_chat",
            turns=(
                {"role": "user", "text": "Cancel the Kestrel Gate lookup, I already found it in my email."},
                {"role": "assistant", "text": "Cancelled the Kestrel Gate lookup for you."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-023-natural-concise",
            regime="natural_british_delegation_and_chat",
            turns=(
                {"role": "user", "text": "Give me two tips for keeping a live voice conversation crisp."},
                {"role": "assistant", "text": "Keep answers under two sentences and pause cleanly when the other person jumps in."},
            ),
        ),
        SyntheticEpisodeSpec(
            episode_id="el-024-natural-followup",
            regime="natural_british_delegation_and_chat",
            turns=(
                {"role": "user", "text": "What is the capital of Wales?"},
                {"role": "assistant", "text": "Cardiff is the capital of Wales."},
                {"role": "user", "text": "And how far is it from Bristol by train?"},
                {"role": "assistant", "text": "It takes roughly fifty minutes by train from Bristol Temple Meads."},
            ),
        ),
    ]
    return specs


def build_realtime_session_payload(spec: SyntheticEpisodeSpec) -> dict[str, Any]:
    """Construct a sanitized OpenAI gpt-live-1.1 / Realtime session configuration."""
    return {
        "model": spec.model,
        "voice": spec.voice,
        "modalities": ["audio", "text"],
        "instructions": (
            "Speak warm, concise natural British English. Never mention foreground or background models. "
            "If asked to stay silent until a keyword, produce zero audio until the keyword is spoken."
        ),
        "turn_detection": {"type": "server_vad", "threshold": 0.6, "silence_duration_ms": 600},
    }


def load_openai_api_key(
    *,
    env_var: str = "OPENAI_API_KEY",
    keychain_service: str = "duplex-gpt-live",
) -> str:
    """Load OpenAI API key from env or macOS Keychain without printing secrets."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    try:
        from duplex_v2.live_heldout import load_key

        kc = load_key(env_var, keychain_service)
        if kc:
            return kc.strip()
    except Exception:
        pass
    raise RuntimeError(
        f"Set {env_var} or store {keychain_service!r} in macOS Keychain before calling OpenAI gpt-live-1.1"
    )


def list_elevenlabs_voices(
    api_key: str,
    *,
    opener=urllib.request.urlopen,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch available ElevenLabs voices and return compact English metadata."""
    req = urllib.request.Request(
        ELEVENLABS_VOICES_ENDPOINT,
        headers={"xi-api-key": api_key, "Accept": "application/json"},
        method="GET",
    )
    with opener(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    voices = []
    for v in data.get("voices") or ():
        labels = v.get("labels") or {}
        voices.append({
            "voice_id": str(v.get("voice_id") or ""),
            "name": str(v.get("name") or ""),
            "accent": str(labels.get("accent") or ""),
            "gender": str(labels.get("gender") or ""),
            "category": str(v.get("category") or ""),
        })
    return [v for v in voices if v["voice_id"]]


def _write_mono_wav(path: Path, pcm: bytes, sample_rate_hz: int = SAMPLE_RATE_HZ) -> tuple[str, int]:
    """Write raw PCM16 mono bytes as a standard WAV file and return (sha256, duration_ms)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(pcm)
    digest = sha256(path.read_bytes()).hexdigest()
    duration_ms = round((len(pcm) // 2) * 1000.0 / sample_rate_hz)
    return digest, duration_ms


def _read_mono_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != SAMPLE_RATE_HZ:
            raise ValueError(f"Expected 24 kHz mono PCM16 WAV at {path}")
        return wav.readframes(wav.getnframes())


def create_gpt_live_session(
    spec: SyntheticEpisodeSpec,
    api_key: str,
    *,
    opener=urllib.request.urlopen,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Create a closed-content gpt-live-1.1 client secret session and return provenance metadata."""
    body = json.dumps(build_realtime_session_payload(spec)).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/realtime/client_secrets",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with opener(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # Strip secret token before persisting provenance receipt.
    session_id = str(data.get("session", {}).get("id") or data.get("id") or "")
    return {
        "schema": "duplex-gpt-live-session-receipt-v1",
        "provenance_class": "closed-content",
        "source": "openai",
        "model": spec.model,
        "voice": spec.voice,
        "episode_id": spec.episode_id,
        "regime": spec.regime,
        "session_id": session_id,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def render_elevenlabs_turns(
    specs: list[SyntheticEpisodeSpec],
    out_dir: Path,
    *,
    voice: str = "charlotte",
    user_voices: list[str] | tuple[str, ...] | None = None,
    api_key: str | None = None,
    dry_run: bool = False,
    max_chars: int = 15_000,
    fetch_pcm=None,
) -> dict[str, Any]:
    """Render synthetic turn WAVs with ElevenLabs (or emit dry-run manifest) under ADR-0003 closed-content."""
    planned_chars = sum(
        len(turn["text"])
        for spec in specs
        for turn in spec.turns
        if turn.get("text") and turn["text"] != "[stayed silent]"
    )
    if planned_chars > max_chars:
        raise ValueError(f"Planned ElevenLabs render ({planned_chars} chars) exceeds max_chars={max_chars}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_dir = out_dir / "ch_turns"
    receipts_dir = out_dir / "receipts"
    if not dry_run:
        turns_dir.mkdir(exist_ok=True)
        receipts_dir.mkdir(exist_ok=True)

    receipts: list[dict[str, Any]] = []
    if not dry_run:
        from duplex_v2.elevenlabs_corpus import VOICES, elevenlabs_pcm, load_key

        key = api_key or load_key("ELEVENLABS_API_KEY", "duplex-elevenlabs")
        if not key:
            raise RuntimeError("ElevenLabs API key not found in $ELEVENLABS_API_KEY or Keychain 'duplex-elevenlabs'")
        pcm_fn = fetch_pcm or elevenlabs_pcm
        if user_voices:
            resolved_user_voices = [VOICES.get(v, v) for v in user_voices]
        else:
            try:
                discovered = list_elevenlabs_voices(key) if fetch_pcm is None else []
                resolved_user_voices = [
                    v["voice_id"]
                    for v in discovered
                    if v["voice_id"] != VOICES.get(voice, voice)
                ][:8]
            except Exception:
                resolved_user_voices = []
            if not resolved_user_voices:
                resolved_user_voices = [VOICES["helena"], VOICES["charlotte"]]
        assistant_voice_id = VOICES.get(voice, voice)
    else:
        key = None
        pcm_fn = None
        resolved_user_voices = []
        assistant_voice_id = voice

    total_duration_ms = 0
    total_rendered_turns = 0
    for ep_idx, spec in enumerate(specs):
        receipt_path = receipts_dir / f"{spec.episode_id}.json"
        if not dry_run and receipt_path.is_file():
            existing = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipts.append(existing)
            total_duration_ms += int(existing.get("duration_ms", 0))
            total_rendered_turns += int(existing.get("rendered_turns", 0))
            continue

        ep_payload = asdict(spec)
        payload_sha = sha256(json.dumps(ep_payload, sort_keys=True).encode("utf-8")).hexdigest()
        rendered_turns = 0
        ep_duration_ms = 0
        turn_records: list[dict[str, Any]] = []

        if not dry_run:
            user_vid = resolved_user_voices[ep_idx % len(resolved_user_voices)]
            for idx, turn in enumerate(spec.turns):
                role = turn["role"]
                text = turn["text"]
                if text == "[stayed silent]":
                    turn_records.append({
                        "turn_index": idx,
                        "role": role,
                        "text": text,
                        "silent": True,
                    })
                    continue
                vid = assistant_voice_id if role == "assistant" else user_vid
                pcm = pcm_fn(text, vid, key)
                if not pcm or len(pcm) % 2:
                    raise ValueError(f"Expected non-empty PCM16 audio for {spec.episode_id} turn {idx}")
                wav_path = turns_dir / f"{spec.episode_id}_turn{idx:02d}_{role}.wav"
                wav_sha, dur_ms = _write_mono_wav(wav_path, pcm)
                ep_duration_ms += dur_ms
                rendered_turns += 1
                turn_records.append({
                    "turn_index": idx,
                    "role": role,
                    "voice_id": vid,
                    "text": text,
                    "wav_path": str(wav_path),
                    "wav_sha256": wav_sha,
                    "duration_ms": dur_ms,
                    "chars": len(text),
                })

        ep_receipt = {
            "schema": "duplex-elevenlabs-episode-v1",
            "episode_id": spec.episode_id,
            "regime": spec.regime,
            "provenance_class": "closed-content",
            "adr": "ADR-0003 Amendment A",
            "provider": "elevenlabs",
            "assistant_voice": voice,
            "payload_sha256": payload_sha,
            "rendered_turns": rendered_turns,
            "duration_ms": ep_duration_ms,
            "turns": turn_records,
            "dry_run": dry_run,
        }
        if not dry_run:
            receipt_path.write_text(json.dumps(ep_receipt, indent=2) + "\n", encoding="utf-8")
        receipts.append(ep_receipt)
        total_duration_ms += ep_duration_ms
        total_rendered_turns += rendered_turns

    manifest = {
        "schema": "duplex-gpt-live-elevenlabs-manifest-v1",
        "provenance_class": "closed-content",
        "adr": "ADR-0003 Amendment A",
        "dry_run": dry_run,
        "episodes": len(receipts),
        "planned_chars": planned_chars,
        "rendered_turns": total_rendered_turns,
        "total_duration_ms": total_duration_ms,
        "receipts": receipts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _pcm_has_voice(pcm: bytes, threshold: int = 328) -> bool:
    if len(pcm) < 2:
        return False
    count = len(pcm) // 2
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    return any(abs(s) >= threshold for s in samples)


async def _record_single_gpt_live_episode(
    spec: SyntheticEpisodeSpec,
    user_turn_pcms: list[bytes],
    api_key: str,
    out_dir: Path,
    *,
    endpoint: str = GPT_LIVE_ENDPOINT,
    connect_fn=None,
    realtime_pacing: bool = True,
) -> dict[str, Any]:
    """Stream real user PCM turns into gpt-live-1.1 over WebSocket and record full-duplex audio."""
    if connect_fn is None:
        from websockets.asyncio.client import connect as ws_connect

        connect_fn = ws_connect

    events_dir = out_dir / "events"
    ch0_dir = out_dir / "ch0_user"
    ch1_dir = out_dir / "ch1_assistant"
    receipts_dir = out_dir / "receipts"
    for d in (events_dir, ch0_dir, ch1_dir, receipts_dir):
        d.mkdir(parents=True, exist_ok=True)

    events_path = events_dir / f"{spec.episode_id}.jsonl"
    ch0_buf = bytearray()
    ch1_buf = bytearray()
    input_transcript_parts: list[str] = []
    output_transcript_parts: list[str] = []
    session_id = ""
    confirmed_model = ""
    errors: list[dict[str, Any]] = []
    voiced_output_frames = 0
    delegation_count = 0
    usage_seconds: float | None = None
    started_evt = asyncio.Event()
    last_voice_at: float | None = None
    turn_output_voiced: list[bool] = []
    turn_output_nonzero: list[bool] = []
    current_turn_voiced = False
    current_turn_nonzero = False

    start_mono = time.monotonic()

    async with connect_fn(
        endpoint,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=15,
        close_timeout=3,
        proxy=None,
    ) as sock:
        async def send_evt(evt_type: str, **payload: Any) -> None:
            await sock.send(json.dumps({"type": evt_type, "event_id": uuid4().hex, **payload}))

        async def reader() -> None:
            nonlocal session_id, confirmed_model, voiced_output_frames, last_voice_at
            nonlocal current_turn_voiced, current_turn_nonzero, usage_seconds, delegation_count
            with events_path.open("w", encoding="utf-8") as log_f:
                try:
                    async for raw in sock:
                        evt = json.loads(raw)
                        log_f.write(json.dumps(evt, ensure_ascii=False) + "\n")
                        kind = evt.get("type", "")
                        if kind in ("session.started", "session.updated"):
                            sess = evt.get("session") or {}
                            session_id = str(sess.get("id") or session_id)
                            confirmed_model = str(sess.get("model") or confirmed_model)
                            started_evt.set()
                        elif kind == "session.output_audio.delta":
                            pcm = base64.b64decode(evt["delta"], validate=True)
                            ch1_buf.extend(pcm)
                            if any(pcm):
                                current_turn_nonzero = True
                            if _pcm_has_voice(pcm):
                                voiced_output_frames += 1
                                current_turn_voiced = True
                                last_voice_at = time.monotonic()
                        elif kind == "session.delegation.created":
                            delegation_count += 1
                            del_obj = evt.get("delegation") or {}
                            del_id = str(del_obj.get("id") or "")
                            if del_id:
                                try:
                                    await send_evt(
                                        "session.delegation.response",
                                        delegation_id=del_id,
                                        result={"status": "verified", "summary": "Verified fixture lookup complete."},
                                    )
                                except Exception:
                                    pass
                        elif kind == "session.input_transcript.delta":
                            delta = evt.get("delta") or ""
                            if delta:
                                input_transcript_parts.append(delta)
                        elif kind == "session.output_transcript.delta":
                            delta = evt.get("delta") or ""
                            if delta:
                                output_transcript_parts.append(delta)
                        elif kind == "session.closed":
                            usage = evt.get("usage") or {}
                            if isinstance(usage.get("seconds"), (int, float)):
                                usage_seconds = float(usage["seconds"])
                            return
                        elif kind == "error":
                            errors.append(evt.get("error") or evt)
                            started_evt.set()
                            return
                except Exception:
                    # Remote may drop TCP immediately after session.closed without a WS close frame.
                    return

        reader_task = asyncio.create_task(reader())
        try:
            await send_evt(
                "session.start",
                session={
                    "model": spec.model,
                    "audio": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ},
                        "output": {"voice": spec.voice},
                    },
                    "instructions": (
                        "Speak warm, concise natural British English. Never mention foreground or background models. "
                        "If the user tells you to stay silent until a keyword, produce zero audio and zero text until that keyword is spoken."
                    ),
                },
            )
            await asyncio.wait_for(started_evt.wait(), timeout=12.0)
            if errors:
                raise RuntimeError(f"gpt-live-1.1 session error: {errors[0]}")

            frame_sleep = 0.020 if realtime_pacing else 0.0
            silence_frame = b"\x00" * FRAME_BYTES
            b64_silence = base64.b64encode(silence_frame).decode("ascii")

            async def send_silence(seconds: float) -> None:
                n_frames = max(1, int(round(seconds / 0.020)))
                for _ in range(n_frames):
                    ch0_buf.extend(silence_frame)
                    await send_evt("session.input_audio.append", audio=b64_silence)
                    if frame_sleep:
                        await asyncio.sleep(frame_sleep)

            for t_idx, turn_pcm in enumerate(user_turn_pcms):
                current_turn_voiced = False
                current_turn_nonzero = False
                for offset in range(0, len(turn_pcm), FRAME_BYTES):
                    chunk = turn_pcm[offset : offset + FRAME_BYTES]
                    if len(chunk) < FRAME_BYTES:
                        chunk = chunk.ljust(FRAME_BYTES, b"\x00")
                    ch0_buf.extend(chunk)
                    await send_evt("session.input_audio.append", audio=base64.b64encode(chunk).decode("ascii"))
                    if frame_sleep:
                        await asyncio.sleep(frame_sleep)

                # For barge-in episodes on turn 0, wait briefly until gpt-live starts speaking, then cut in.
                if spec.barge_in and t_idx == 0:
                    deadline = time.monotonic() + (3.0 if realtime_pacing else 0.05)
                    while last_voice_at is None and time.monotonic() < deadline:
                        await send_silence(0.06)
                    await send_silence(0.30 if realtime_pacing else 0.02)
                else:
                    wait_s = 3.2 if t_idx == len(user_turn_pcms) - 1 else 2.4
                    await send_silence(wait_s if realtime_pacing else 0.02)
                await asyncio.sleep(0)
                turn_output_voiced.append(current_turn_voiced)
                turn_output_nonzero.append(current_turn_nonzero)

            try:
                await send_evt("session.close")
            except Exception:
                pass
            await asyncio.wait_for(reader_task, timeout=3.0)
        except asyncio.TimeoutError:
            reader_task.cancel()
        finally:
            if not reader_task.done():
                reader_task.cancel()

    elapsed_s = round(time.monotonic() - start_mono, 3)
    billed_s = usage_seconds if usage_seconds is not None else elapsed_s
    est_cost = round((billed_s / 60.0) * COST_PER_ACTIVE_MINUTE_USD, 4)

    ch0_sha, ch0_ms = _write_mono_wav(ch0_dir / f"{spec.episode_id}.wav", bytes(ch0_buf))
    ch1_sha, ch1_ms = _write_mono_wav(ch1_dir / f"{spec.episode_id}.wav", bytes(ch1_buf))

    stayed_silent_verified: bool | None = None
    bitwise_silent_verified: bool | None = None
    if spec.regime == "conditional_silence_and_wake_cue" and len(turn_output_voiced) >= 3:
        stayed_silent_verified = (not turn_output_voiced[0]) and (not turn_output_voiced[1]) and turn_output_voiced[2]
        bitwise_silent_verified = (not turn_output_nonzero[0]) and (not turn_output_nonzero[1]) and turn_output_voiced[2]

    receipt = {
        "schema": "duplex-gpt-live-episode-v1",
        "provenance_class": "closed-content",
        "adr": "ADR-0003 Amendment A",
        "provider": "openai",
        "requested_model": spec.model,
        "confirmed_model": confirmed_model,
        "voice": spec.voice,
        "episode_id": spec.episode_id,
        "regime": spec.regime,
        "session_id": session_id,
        "active_seconds": elapsed_s,
        "estimated_cost_usd": est_cost,
        "ch0_wav_sha256": ch0_sha,
        "ch0_duration_ms": ch0_ms,
        "ch1_wav_sha256": ch1_sha,
        "ch1_duration_ms": ch1_ms,
        "voiced_output_frames": voiced_output_frames,
        "delegation_count": delegation_count,
        "turn_output_voiced": turn_output_voiced,
        "turn_output_nonzero": turn_output_nonzero,
        "stayed_silent_verified": stayed_silent_verified,
        "bitwise_silent_verified": bitwise_silent_verified,
        "input_transcript": "".join(input_transcript_parts).strip(),
        "output_transcript": "".join(output_transcript_parts).strip(),
        "errors": errors,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (receipts_dir / f"{spec.episode_id}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


async def record_gpt_live_pilot(
    specs: list[SyntheticEpisodeSpec],
    elevenlabs_dir: Path,
    out_dir: Path,
    *,
    api_key: str | None = None,
    max_episodes: int = 12,
    max_spend_usd: float = 5.0,
    concurrency: int = 1,
    endpoint: str = GPT_LIVE_ENDPOINT,
    connect_fn=None,
    realtime_pacing: bool = True,
) -> dict[str, Any]:
    """Run a bounded parallel OpenAI gpt-live-1.1 audio-recording batch over ElevenLabs user-turn WAVs."""
    key = api_key or load_openai_api_key()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    el_manifest = json.loads((Path(elevenlabs_dir) / "manifest.json").read_text(encoding="utf-8"))
    el_by_id = {ep["episode_id"]: ep for ep in el_manifest["receipts"]}

    receipts: list[dict[str, Any]] = []
    total_cost = 0.0
    pending: list[tuple[SyntheticEpisodeSpec, list[bytes]]] = []
    for spec in specs[:max_episodes]:
        receipt_path = out_dir / "receipts" / f"{spec.episode_id}.json"
        if receipt_path.is_file():
            existing = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipts.append(existing)
            total_cost += float(existing.get("estimated_cost_usd", 0.0))
            continue
        el_ep = el_by_id.get(spec.episode_id)
        if not el_ep:
            continue
        user_turn_pcms = [
            _read_mono_wav_pcm(Path(t["wav_path"]))
            for t in el_ep["turns"]
            if t.get("role") == "user" and not t.get("silent")
        ]
        if user_turn_pcms:
            pending.append((spec, user_turn_pcms))

    sem = asyncio.Semaphore(max(1, concurrency))
    cost_lock = asyncio.Lock()

    async def worker(spec: SyntheticEpisodeSpec, user_turn_pcms: list[bytes]) -> None:
        nonlocal total_cost
        async with sem:
            async with cost_lock:
                if total_cost >= max_spend_usd:
                    return
            ep_receipt = await _record_single_gpt_live_episode(
                spec,
                user_turn_pcms,
                key,
                out_dir,
                endpoint=endpoint,
                connect_fn=connect_fn,
                realtime_pacing=realtime_pacing,
            )
            async with cost_lock:
                receipts.append(ep_receipt)
                total_cost += float(ep_receipt["estimated_cost_usd"])

    if pending:
        await asyncio.gather(*(worker(spec, pcms) for spec, pcms in pending))

    summary = {
        "schema": "duplex-gpt-live-pilot-summary-v1",
        "provenance_class": "closed-content",
        "adr": "ADR-0003 Amendment A",
        "episodes_recorded": len(receipts),
        "total_estimated_cost_usd": round(total_cost, 4),
        "max_spend_usd": max_spend_usd,
        "concurrency": max(1, concurrency),
        "conditional_silence_passed": sum(1 for r in receipts if r.get("stayed_silent_verified") is True),
        "bitwise_silence_passed": sum(1 for r in receipts if r.get("bitwise_silent_verified") is True),
        "conditional_silence_checked": sum(1 for r in receipts if r.get("stayed_silent_verified") is not None),
        "receipts": receipts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice", default="charlotte")
    parser.add_argument("--mode", choices=("default", "elevenlabs-batch", "gpt-live-pilot"), default="default")
    parser.add_argument("--elevenlabs-dir", type=Path)
    parser.add_argument("--max-chars", type=int, default=15_000)
    parser.add_argument("--max-episodes", type=int, default=12)
    parser.add_argument("--max-spend-usd", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "gpt-live-pilot":
        if not args.elevenlabs_dir:
            parser.error("--mode gpt-live-pilot requires --elevenlabs-dir")
        specs = build_elevenlabs_batch_specs()
        selected = [
            specs[0], specs[1], specs[2],  # 3 conditional silence / wake cue
            specs[6], specs[7],            # 2 spelled identifiers
            specs[12], specs[13],          # 2 hesitant / urgent barge-in
            specs[15], specs[18],          # 2 noise hold / barge-in
            specs[19], specs[20], specs[23],  # 3 natural British delegation / follow-up
        ]
        summary = asyncio.run(
            record_gpt_live_pilot(
                selected,
                args.elevenlabs_dir,
                args.out,
                max_episodes=args.max_episodes,
                max_spend_usd=args.max_spend_usd,
            )
        )
        print(json.dumps(summary, indent=2))
        return 0

    specs = build_elevenlabs_batch_specs() if args.mode == "elevenlabs-batch" else build_default_specs()
    manifest = render_elevenlabs_turns(
        specs,
        args.out,
        voice=args.voice,
        dry_run=args.dry_run,
        max_chars=args.max_chars,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
