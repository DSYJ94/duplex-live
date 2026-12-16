"""Speechify Simba Duet v1 two-channel dialogue client, validator, and pilot builder."""

import argparse
import base64
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4
import wave

DUET_ENDPOINT = "https://api.speechify.ai/v1/audio/duet"
VOICES_ENDPOINT = "https://api.speechify.ai/v1/voices"
CONSENT_CHALLENGES_ENDPOINT = "https://api.speechify.ai/v1/voices/consent-challenges"
SPEECHIFY_VERSION = "2026-09-13"

SOUND_TAGS = frozenset({
    "[clears throat]",
    "[coughs]",
    "[gasps]",
    "[giggles]",
    "[groans]",
    "[laughs]",
    "[lip smack]",
    "[sighs]",
})
BACKCHANNEL_ONLY_TAG = "[mhm]"
ALL_SOUND_TAGS = SOUND_TAGS | {BACKCHANNEL_ONLY_TAG}

_TOP_LEVEL_KEYS = frozenset({
    "speakers",
    "turns",
    "turn_pacing",
    "channels",
    "audio_format",
    "enable_speech_marks",
    "enable_normalization",
    "seed",
    "max_duration_seconds",
    "safety_identifier",
})
_SPEAKER_KEYS = frozenset({"id", "voice_id", "voice_url"})
_SINGLE_TURN_KEYS = frozenset({"speaker", "text", "start_offset_ms", "start_at", "interrupt", "overlays"})
_OVERLAY_KEYS = frozenset({"speaker", "text", "at", "wait"})
_SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_SOUND_TAG_RE = re.compile(r"\[[^\[\]]+\]")
_MAX_COMPILED_TURNS = 32
_MAX_WORDS = 400
_MAX_CHARS = 4000
_MAX_DURATION_S = 153.6


def load_speechify_api_key(*, env_var: str = "SPEECHIFY_API_KEY", keychain_service: str = "SPEECHIFY_API_KEY") -> str:
    """Load the Speechify API key from env or macOS Keychain without exposing it."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    user = os.environ.get("USER", "").strip()
    cmds = []
    if user:
        cmds.append(["security", "find-generic-password", "-a", user, "-s", keychain_service, "-w"])
    cmds.append(["security", "find-generic-password", "-s", keychain_service, "-w"])
    for cmd in cmds:
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
            if out:
                return out
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError(
        f"Speechify API key not found in ${env_var} or macOS Keychain service {keychain_service!r}"
    )


def _canonical_sound_tag(raw: str) -> str | None:
    inner = " ".join(raw[1:-1].strip().casefold().split())
    candidate = f"[{inner}]"
    return candidate if candidate in ALL_SOUND_TAGS else None


def _strip_edge_punctuation(token: str) -> str:
    while token and unicodedata.category(token[0]).startswith("P"):
        token = token[1:]
    while token and unicodedata.category(token[-1]).startswith("P"):
        token = token[:-1]
    return token


def tokenize_turn_words(text: str) -> list[str]:
    """Tokenize and normalize written words per Simba Duet v1 Section 3.4."""
    if not isinstance(text, str):
        raise ValueError("Turn text must be a string")
    raw_tokens: list[str] = []
    pos = 0
    for match in _SOUND_TAG_RE.finditer(text):
        canonical = _canonical_sound_tag(match.group(0))
        if canonical is not None:
            before = text[pos:match.start()].strip()
            if before:
                raw_tokens.extend(before.split())
            raw_tokens.append(canonical)
            pos = match.end()
    tail = text[pos:].strip()
    if tail:
        raw_tokens.extend(tail.split())

    normalized: list[str] = []
    for tok in raw_tokens:
        if _canonical_sound_tag(tok) is not None:
            normalized.append(_canonical_sound_tag(tok))
            continue
        cleaned = _strip_edge_punctuation(unicodedata.normalize("NFKC", tok).casefold())
        if cleaned:
            normalized.append(cleaned)
    return normalized


def _validate_anchor(anchor, target_words: list[str], *, context: str) -> tuple[int, int]:
    """Validate an Anchor (phrase string or 0-based word index) and return [start, end) word span."""
    if isinstance(anchor, dict):
        if set(anchor) != {"word"} or type(anchor["word"]) is not int:
            raise ValueError(f"{context}: word anchor must be {{\"word\": int}}")
        idx = anchor["word"]
        if not 0 <= idx < len(target_words):
            raise ValueError(f"{context}: word index {idx} out of range [0, {len(target_words)})")
        return idx, idx + 1
    if isinstance(anchor, str) and anchor.strip():
        phrase_words = tokenize_turn_words(anchor)
        if not phrase_words:
            raise ValueError(f"{context}: anchor phrase {anchor!r} has no searchable words")
        m = len(phrase_words)
        matches = [
            i for i in range(len(target_words) - m + 1)
            if target_words[i:i + m] == phrase_words
        ]
        if not matches:
            raise ValueError(f"{context}: anchor {anchor!r} does not occur in target turn")
        if len(matches) > 1:
            raise ValueError(f"{context}: anchor {anchor!r} is ambiguous ({len(matches)} matches)")
        return matches[0], matches[0] + m
    raise ValueError(f"{context}: invalid anchor {anchor!r}")


def word_index_anchor(turn_text: str, phrase: str) -> dict[str, int]:
    """Compile a unique phrase match inside turn_text to an unambiguous 0-based {\"word\": k} anchor."""
    words = tokenize_turn_words(turn_text)
    start, _ = _validate_anchor(phrase, words, context="word_index_anchor")
    return {"word": start}


def compiled_turn_count(turns: list[dict]) -> int:
    """Count compiled turns after expanding simultaneous entries and wait=True overlays."""
    total = 0
    for turn in turns:
        if "simultaneous" in turn:
            total += 2
        else:
            wait_overlays = sum(1 for ov in turn.get("overlays") or () if ov.get("wait") is True)
            total += 1 + 2 * wait_overlays
    return total


def _has_spoken_words_without_unsupported_only(text: str, *, allow_mhm: bool) -> None:
    stripped_any = False
    remaining = text
    for match in _SOUND_TAG_RE.finditer(text):
        canonical = _canonical_sound_tag(match.group(0))
        if canonical == BACKCHANNEL_ONLY_TAG and not allow_mhm:
            stripped_any = True
            remaining = remaining.replace(match.group(0), " ", 1)
    if stripped_any and not tokenize_turn_words(remaining):
        raise ValueError("[mhm] alone is only allowed in wait=false backchannel overlays")


def validate_duet_request(payload: dict) -> dict:
    """Validate a POST /v1/audio/duet payload against Simba Duet v1 rules."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    unknown = set(payload) - _TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"Unknown top-level keys: {sorted(unknown)}")
    if "speakers" not in payload or "turns" not in payload:
        raise ValueError("Payload requires 'speakers' and 'turns'")

    speakers = payload["speakers"]
    if not isinstance(speakers, list) or len(speakers) != 2:
        raise ValueError("'speakers' must contain exactly 2 entries")
    speaker_ids: list[str] = []
    for idx, spk in enumerate(speakers):
        if not isinstance(spk, dict) or set(spk) - _SPEAKER_KEYS:
            raise ValueError(f"Invalid speaker object at index {idx}")
        sid = spk.get("id")
        if not isinstance(sid, str) or not _SPEAKER_ID_RE.fullmatch(sid):
            raise ValueError(f"Invalid speaker id: {sid!r}")
        has_vid = isinstance(spk.get("voice_id"), str) and bool(spk["voice_id"].strip())
        has_vurl = isinstance(spk.get("voice_url"), str) and bool(spk["voice_url"].strip())
        if has_vid == has_vurl:
            raise ValueError(f"Speaker {sid!r} must set exactly one of 'voice_id' or 'voice_url'")
        speaker_ids.append(sid)
    if len(set(speaker_ids)) != 2:
        raise ValueError("Speaker IDs must be distinct")
    valid_speakers = set(speaker_ids)

    if "turn_pacing" in payload and payload["turn_pacing"] not in {"natural", "tight"}:
        raise ValueError("turn_pacing must be 'natural' or 'tight'")
    if "channels" in payload and payload["channels"] not in {"stereo", "mix"}:
        raise ValueError("channels must be 'stereo' or 'mix'")
    if "audio_format" in payload and payload["audio_format"] not in {"wav", "pcm"}:
        raise ValueError("audio_format must be 'wav' or 'pcm'")
    for bkey in ("enable_speech_marks", "enable_normalization"):
        if bkey in payload and type(payload[bkey]) is not bool:
            raise ValueError(f"{bkey} must be a JSON boolean")
    if "seed" in payload and (type(payload["seed"]) is not int or not 0 <= payload["seed"] <= 4294967295):
        raise ValueError("seed must be an integer in [0, 2^32 - 1]")
    if "max_duration_seconds" in payload:
        md = payload["max_duration_seconds"]
        if type(md) not in (int, float) or not 0 < md <= _MAX_DURATION_S:
            raise ValueError(f"max_duration_seconds must be in (0, {_MAX_DURATION_S}]")

    turns = payload["turns"]
    if not isinstance(turns, list) or not 1 <= len(turns) <= _MAX_COMPILED_TURNS:
        raise ValueError(f"'turns' must have 1..{_MAX_COMPILED_TURNS} entries")
    compiled = compiled_turn_count(turns)
    if compiled > _MAX_COMPILED_TURNS:
        raise ValueError(f"Compiled turns ({compiled}) exceed max {_MAX_COMPILED_TURNS}")

    spoken_counts = {sid: 0 for sid in speaker_ids}
    total_chars = 0
    total_words = 0
    prev_target: tuple[str, list[str]] | None = None

    for t_idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"Turn {t_idx} must be an object")
        if "simultaneous" in turn:
            if set(turn) != {"simultaneous"}:
                raise ValueError(f"Turn {t_idx}: simultaneous turn cannot combine other fields")
            pair = turn["simultaneous"]
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Turn {t_idx}: simultaneous must have exactly 2 entries")
            sim_speakers = set()
            sim_candidates: list[tuple[str, list[str], int]] = []
            for s_idx, item in enumerate(pair):
                if not isinstance(item, dict) or set(item) != {"speaker", "text"}:
                    raise ValueError(f"Turn {t_idx} simultaneous[{s_idx}] must only have 'speaker' and 'text'")
                sid, txt = item["speaker"], item["text"]
                if sid not in valid_speakers:
                    raise ValueError(f"Turn {t_idx} simultaneous[{s_idx}] unknown speaker {sid!r}")
                if not isinstance(txt, str) or not txt.strip():
                    raise ValueError(f"Turn {t_idx} simultaneous[{s_idx}] text must be non-empty")
                _has_spoken_words_without_unsupported_only(txt, allow_mhm=False)
                words = tokenize_turn_words(txt)
                if not words:
                    raise ValueError(f"Turn {t_idx} simultaneous[{s_idx}] has no spoken words")
                sim_speakers.add(sid)
                spoken_counts[sid] += 1
                total_chars += len(txt)
                total_words += len(words)
                sim_candidates.append((sid, words, len(txt)))
            if len(sim_speakers) != 2:
                raise ValueError(f"Turn {t_idx}: simultaneous entries must use 2 distinct speakers")
            # Longer estimated line becomes the target for a subsequent start_at (ties -> speakers[0]).
            winner = max(sim_candidates, key=lambda c: (c[2], c[0] == speaker_ids[0]))
            prev_target = (winner[0], winner[1])
            continue

        unknown_turn = set(turn) - _SINGLE_TURN_KEYS
        if unknown_turn:
            raise ValueError(f"Turn {t_idx} unknown keys: {sorted(unknown_turn)}")
        sid = turn.get("speaker")
        txt = turn.get("text")
        if sid not in valid_speakers:
            raise ValueError(f"Turn {t_idx} unknown speaker {sid!r}")
        if not isinstance(txt, str) or not txt.strip():
            raise ValueError(f"Turn {t_idx} text must be non-empty")
        _has_spoken_words_without_unsupported_only(txt, allow_mhm=False)
        words = tokenize_turn_words(txt)
        if not words:
            raise ValueError(f"Turn {t_idx} has no spoken words")
        spoken_counts[sid] += 1
        total_chars += len(txt)
        total_words += len(words)

        has_offset = "start_offset_ms" in turn and turn["start_offset_ms"] is not None
        has_start_at = "start_at" in turn and turn["start_at"] is not None
        has_interrupt = turn.get("interrupt") is True
        if "interrupt" in turn and type(turn["interrupt"]) is not bool:
            raise ValueError(f"Turn {t_idx}: interrupt must be a boolean")
        if sum((has_offset, has_start_at, has_interrupt)) > 1:
            raise ValueError(f"Turn {t_idx}: start_offset_ms, start_at, and interrupt are mutually exclusive")

        needs_other_prev = has_start_at or has_interrupt
        if has_offset:
            offset = turn["start_offset_ms"]
            if type(offset) is not int or not -2500 <= offset <= 3000:
                raise ValueError(f"Turn {t_idx}: start_offset_ms {offset!r} must be int in [-2500, 3000]")
            if offset < 0:
                needs_other_prev = True

        if needs_other_prev:
            if prev_target is None or prev_target[0] == sid:
                raise ValueError(
                    f"Turn {t_idx}: negative start_offset_ms / start_at / interrupt requires an immediately preceding other-speaker turn"
                )
            if has_start_at:
                _validate_anchor(turn["start_at"], prev_target[1], context=f"Turn {t_idx} start_at")

        overlays = turn.get("overlays") or ()
        if not isinstance(overlays, list if "overlays" in turn else (list, tuple)):
            raise ValueError(f"Turn {t_idx}: overlays must be a list")
        spans: list[tuple[int, int]] = []
        for o_idx, ov in enumerate(overlays):
            if not isinstance(ov, dict) or set(ov) - _OVERLAY_KEYS:
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] invalid keys")
            ov_sid = ov.get("speaker")
            ov_txt = ov.get("text")
            if ov_sid not in valid_speakers or ov_sid == sid:
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] speaker must be the other speaker")
            if not isinstance(ov_txt, str) or not ov_txt.strip():
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] text must be non-empty")
            wait_val = ov.get("wait", False)
            if type(wait_val) is not bool:
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] wait must be boolean")
            _has_spoken_words_without_unsupported_only(ov_txt, allow_mhm=(not wait_val))
            ov_words = tokenize_turn_words(ov_txt)
            if not ov_words:
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] has no spoken words")
            if "at" not in ov:
                raise ValueError(f"Turn {t_idx} overlay[{o_idx}] missing 'at' anchor")
            span = _validate_anchor(ov["at"], words, context=f"Turn {t_idx} overlay[{o_idx}].at")
            spans.append(span)
            spoken_counts[ov_sid] += 1
            total_chars += len(ov_txt)
            total_words += len(ov_words)
        spans.sort()
        for i in range(len(spans) - 1):
            if spans[i][1] >= spans[i + 1][0]:
                raise ValueError(f"Turn {t_idx}: overlays must have >=1 host word between non-overlapping anchors")
        prev_target = (sid, words)

    if any(count < 1 for count in spoken_counts.values()):
        raise ValueError("Both speakers must speak at least 1 word")
    if total_words > _MAX_WORDS:
        raise ValueError(f"Script has {total_words} words (max {_MAX_WORDS})")
    if total_chars > _MAX_CHARS:
        raise ValueError(f"Script has {total_chars} characters (max {_MAX_CHARS})")
    return {
        "compiled_turns": compiled,
        "total_words": total_words,
        "total_chars": total_chars,
    }


def list_voices(api_key: str, *, max_pages: int = 20, timeout: float = 30.0) -> list[dict]:
    """Fetch all voices visible to the workspace via cursor pagination."""
    voices: list[dict] = []
    cursor: str | None = None
    for _ in range(max_pages):
        url = VOICES_ENDPOINT if cursor is None else f"{VOICES_ENDPOINT}?{urlencode({'cursor': cursor})}"
        req = Request(url, headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list):
            voices.extend(data)
            break
        voices.extend(data.get("voices") or [])
        if not data.get("has_more") or not data.get("next_cursor"):
            break
        cursor = data["next_cursor"]
    return voices


def filter_english_voices(voices: list[dict], *, british_only: bool = False) -> list[dict]:
    """Return normalized summaries of English (or British English) voices."""
    results = []
    for v in voices:
        locales: set[str] = set()
        if isinstance(v.get("locale"), str) and v["locale"]:
            locales.add(v["locale"])
        for model in v.get("models") or ():
            for lang in model.get("languages") or ():
                if isinstance(lang, dict) and lang.get("locale"):
                    locales.add(lang["locale"])
        tags = [str(t) for t in (v.get("tags") or ())]
        is_english = any(loc.lower().startswith("en") for loc in locales) or v.get("type") == "personal"
        if not is_english:
            continue
        blob = " ".join((*locales, *tags, str(v.get("display_name", "")))).lower()
        is_british = ("en-gb" in blob) or ("accent:british" in blob) or ("british" in blob)
        if british_only and not is_british:
            continue
        results.append({
            "id": v.get("id"),
            "display_name": v.get("display_name"),
            "gender": v.get("gender"),
            "type": v.get("type"),
            "locales": sorted(locales),
            "tags": tags,
        })
    results.sort(key=lambda item: (item["type"] != "personal", str(item["display_name"] or ""), str(item["id"] or "")))
    return results


def create_consent_challenge(api_key: str, full_name: str, *, idempotency_key: str | None = None, timeout: float = 30.0) -> dict:
    """Create a single-use verified-consent challenge phrase for POST /v1/voices."""
    body = json.dumps({"full_name": full_name}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Speechify-Version": SPEECHIFY_VERSION,
        "Idempotency-Key": idempotency_key or str(uuid4()),
    }
    req = Request(CONSENT_CHALLENGES_ENDPOINT, data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"----duplexSimbaBoundary{uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    for name, (filename, content, content_type) in files.items():
        header = (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        chunks.append(header + content + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def create_voice_clone(
    api_key: str,
    name: str,
    gender: str,
    sample_wav: Path,
    consent_challenge_id: str,
    consent_recording_wav: Path,
    *,
    timeout: float = 60.0,
) -> dict:
    """Register a consented cloned voice via Speechify's two-leg verified consent flow."""
    if gender not in {"male", "female", "not_specified"}:
        raise ValueError("gender must be 'male', 'female', or 'not_specified'")
    body, content_type = _encode_multipart(
        fields={"name": name, "gender": gender, "consent_challenge_id": consent_challenge_id},
        files={
            "sample": (sample_wav.name, sample_wav.read_bytes(), "audio/wav"),
            "consent_recording": (consent_recording_wav.name, consent_recording_wav.read_bytes(), "audio/wav"),
        },
    )
    req = Request(
        VOICES_ENDPOINT,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Speechify-Version": SPEECHIFY_VERSION,
            "Content-Type": content_type,
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def split_stereo_wav(stereo_bytes: bytes) -> tuple[bytes, bytes, dict]:
    """Split a 24 kHz 2-channel PCM16 WAV into isolated ch0 (left) and ch1 (right) mono WAVs."""
    with wave.open(io.BytesIO(stereo_bytes), "rb") as src:
        channels = src.getnchannels()
        sampwidth = src.getsampwidth()
        rate = src.getframerate()
        nframes = src.getnframes()
        raw = src.readframes(nframes)
    if channels != 2 or sampwidth != 2:
        raise ValueError(f"Expected stereo PCM16 WAV, got channels={channels} sampwidth={sampwidth}")
    samples = struct.unpack(f"<{nframes * 2}h", raw)
    left = samples[0::2]
    right = samples[1::2]

    def encode_mono(ch_samples: tuple[int, ...]) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as dst:
            dst.setnchannels(1)
            dst.setsampwidth(2)
            dst.setframerate(rate)
            dst.writeframes(struct.pack(f"<{len(ch_samples)}h", *ch_samples))
        return buf.getvalue()

    ch0_bytes = encode_mono(left)
    ch1_bytes = encode_mono(right)
    ch0_full = sum(1 for x in left if x in (-32768, 32767))
    ch1_full = sum(1 for x in right if x in (-32768, 32767))
    stats = {
        "sample_rate_hz": rate,
        "frames": nframes,
        "duration_ms": round(nframes * 1000.0 / rate, 2),
        "ch0_full_scale_samples": ch0_full,
        "ch1_full_scale_samples": ch1_full,
    }
    return ch0_bytes, ch1_bytes, stats


def synthesize_duet(
    payload: dict,
    api_key: str,
    *,
    idempotency_key: str | None = None,
    timeout: float = 300.0,
    max_retries: int = 3,
    opener=urlopen,
) -> tuple[dict, str, str]:
    """Validate and call POST /v1/audio/duet with safe Idempotency-Key retries."""
    validate_duet_request(payload)
    idem = idempotency_key or str(uuid4())
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Idempotency-Key": idem,
    }
    for attempt in range(max_retries):
        req = Request(DUET_ENDPOINT, data=body, headers=headers, method="POST")
        try:
            with opener(req, timeout=timeout) as resp:
                request_id = resp.headers.get("Speechify-Request-Id", "")
                data = json.loads(resp.read().decode("utf-8"))
                return data, request_id, idem
        except HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace")
            if err.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = err.headers.get("Retry-After") if err.headers else None
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 2.0 * (attempt + 1)
                time.sleep(min(delay, 30.0))
                continue
            raise RuntimeError(f"Simba Duet HTTP {err.code}: {err_body[:300]}") from None
        except URLError as err:
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Simba Duet network error: {err.reason}") from None
    raise RuntimeError("Simba Duet failed after retries")


def build_pilot_roster(user_voices: list[str], assistant_voice_id: str) -> list[dict]:
    """Build a 12-episode British duplex pilot covering all 6 duplex regimes."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")

    def ep(
        episode_id: str,
        regime: str,
        idx: int,
        turns: list[dict],
        *,
        turn_pacing: str = "natural",
        seed: int = 0,
    ) -> dict:
        user_vid = user_voices[idx % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": seed,
        }
        stats = validate_duet_request(payload)
        return {
            "episode_id": episode_id,
            "regime": regime,
            "payload": payload,
            **stats,
        }

    # 1. Minimal-pair hesitation vs turn-end (4 episodes: 2 lexical pairs)
    t1_hes = "So I wanted to check the train times to Manchester... um, actually wait a moment."
    t1_end = "So I wanted to check the train times to Manchester tomorrow morning."
    t2_hes = "Could you look up the platform number for the Bristol train... let me find the ticket."
    t2_end = "Could you look up the platform number for the eight fifteen Bristol train?"

    # 2. Listening backchannels [mhm] (wait: false, 2 episodes)
    bc1_host = "I walked down to the harbour office this morning to drop off the signed form before noon."
    bc2_host = "First we checked the north gate lock, and then we tested the backup battery in the shed."

    # 3. Mid-sentence word-indexed barge-in redirect (2 episodes)
    barge1_a = "I can check the inspection code for Cedar Beacon right away, let me pull up the—"
    barge2_a = "The standard return ticket from Paddington to Reading costs twenty-four pounds and—"

    # 4. Talk-through floor resistance (1 episode)
    talk_a = "Hold on, if we submit the dispatch sheet before five o'clock the courier still picks it up tonight."

    # 5. Dual-start collision + yield (1 episode)
    # 6. Async S1 -> S2 bridge + unrelated chatter while pending + verified readout (2 episodes)

    episodes = [
        ep(
            "pilot-01-hesitation-pair-a",
            "hesitation_vs_end",
            0,
            [
                {"speaker": "user", "text": t1_hes},
                {"speaker": "assistant", "text": "Take your time, I am listening.", "start_offset_ms": 1400},
                {"speaker": "user", "text": "Right, the ten thirty service from Euston, please."},
                {"speaker": "assistant", "text": "Got it. The ten thirty from Euston usually runs from platform six."},
            ],
        ),
        ep(
            "pilot-02-turnend-pair-a",
            "hesitation_vs_end",
            0,
            [
                {"speaker": "user", "text": t1_end},
                {"speaker": "assistant", "text": "Sure, morning trains to Manchester leave every twenty minutes from Euston."},
            ],
        ),
        ep(
            "pilot-03-hesitation-pair-b",
            "hesitation_vs_end",
            1,
            [
                {"speaker": "user", "text": t2_hes},
                {"speaker": "assistant", "text": "[clears throat] No rush, let me know when you have it.", "start_offset_ms": 1500},
                {"speaker": "user", "text": "Here it is, the eight fifteen from Paddington."},
                {"speaker": "assistant", "text": "Thank you. That service departs from platform four."},
            ],
        ),
        ep(
            "pilot-04-turnend-pair-b",
            "hesitation_vs_end",
            1,
            [
                {"speaker": "user", "text": t2_end},
                {"speaker": "assistant", "text": "The eight fifteen Bristol train departs from platform four."},
            ],
        ),
        ep(
            "pilot-05-backchannel-a",
            "backchannel_overlay",
            0,
            [
                {
                    "speaker": "user",
                    "text": bc1_host,
                    "overlays": [
                        {"speaker": "assistant", "text": "[mhm]", "at": word_index_anchor(bc1_host, "harbour office"), "wait": False},
                        {"speaker": "assistant", "text": "Right.", "at": word_index_anchor(bc1_host, "signed form"), "wait": False},
                    ],
                },
                {"speaker": "assistant", "text": "Did they give you a receipt number at the desk?"},
            ],
        ),
        ep(
            "pilot-06-backchannel-b",
            "backchannel_overlay",
            1,
            [
                {
                    "speaker": "assistant",
                    "text": bc2_host,
                    "overlays": [
                        {"speaker": "user", "text": "[mhm]", "at": word_index_anchor(bc2_host, "north gate"), "wait": False},
                        {"speaker": "user", "text": "Okay.", "at": word_index_anchor(bc2_host, "backup battery"), "wait": False},
                    ],
                },
                {"speaker": "user", "text": "Great, was the battery voltage steady?"},
                {"speaker": "assistant", "text": "Yes, completely steady at twelve point six volts."},
            ],
        ),
        ep(
            "pilot-07-barge-redirect-a",
            "barge_in_redirect",
            0,
            [
                {"speaker": "user", "text": "Check the inspection code for Cedar Beacon, please."},
                {
                    "speaker": "assistant",
                    "text": barge1_a,
                },
                {
                    "speaker": "user",
                    "text": "Actually, make that Birch Harbour instead.",
                    "start_at": word_index_anchor(barge1_a, "let me pull"),
                },
                {"speaker": "assistant", "text": "Right, switching to Birch Harbour now.", "start_offset_ms": 150},
            ],
        ),
        ep(
            "pilot-08-barge-redirect-b",
            "barge_in_redirect",
            1,
            [
                {"speaker": "user", "text": "How much is a return ticket from Paddington to Reading?"},
                {"speaker": "assistant", "text": barge2_a},
                {
                    "speaker": "user",
                    "text": "Sorry, I meant off-peak with a railcard!",
                    "start_at": word_index_anchor(barge2_a, "twenty-four"),
                },
                {"speaker": "assistant", "text": "Ah, with a railcard that comes down to sixteen pounds."},
            ],
        ),
        ep(
            "pilot-09-talk-through",
            "talk_through_resistance",
            0,
            [
                {
                    "speaker": "user",
                    "text": talk_a,
                    "overlays": [
                        {"speaker": "assistant", "text": "Wait, let me—", "at": word_index_anchor(talk_a, "before five"), "wait": False},
                    ],
                },
                {"speaker": "assistant", "text": "Fair enough, I will send the dispatch sheet straight away."},
            ],
            turn_pacing="tight",
        ),
        ep(
            "pilot-10-simultaneous-collision",
            "simultaneous_collision",
            1,
            [
                {
                    "simultaneous": [
                        {"speaker": "user", "text": "Sorry, I wanted to ask—"},
                        {"speaker": "assistant", "text": "Oh, quick update—"},
                    ]
                },
                {"speaker": "user", "text": "[laughs] Oh sorry, you go ahead first."},
                {"speaker": "assistant", "text": "Cheers! Just letting you know the parcel arrived safely."},
            ],
        ),
        ep(
            "pilot-11-async-s2-chatter-a",
            "async_s2_pending_chatter",
            0,
            [
                {"speaker": "user", "text": "Can you check the latest delivery slot for Oakridge Depot?"},
                {"speaker": "assistant", "text": "I'll check that for you. Carry on if you have anything else."},
                {"speaker": "user", "text": "While that runs, what is seven times six?"},
                {"speaker": "assistant", "text": "Seven times six is forty-two. And the Oakridge slot is confirmed for four thirty."},
            ],
        ),
        ep(
            "pilot-12-async-s2-chatter-b",
            "async_s2_pending_chatter",
            1,
            [
                {"speaker": "user", "text": "Could you look up the maintenance rota for Friday afternoon?"},
                {"speaker": "assistant", "text": "Let me look into that. Feel free to ask another question while it runs."},
                {"speaker": "user", "text": "Thanks, what is the capital of Scotland?"},
                {"speaker": "assistant", "text": "Edinburgh. Also, your Friday rota update came back: Sam covers the late shift."},
            ],
        ),
    ]
    return episodes


def build_batch03_roster(
    user_voices: list[str],
    assistant_voice_id: str,
    *,
    batch_id: str = "batch-03",
    max_chars: int = 16_500,
) -> list[dict]:
    """Build batch-03: high-overlap barge-ins, talk-through resistance, wake cues, spelled IDs, and British chat."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    episodes: list[dict] = []
    running_chars = 0
    seq = 0

    def try_add(slug: str, regime: str, turns: list[dict], *, turn_pacing: str = "natural") -> bool:
        nonlocal running_chars, seq
        seq += 1
        user_vid = user_voices[(seq - 1) % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": (seq * 11) % 97,
        }
        stats = validate_duet_request(payload)
        chars = int(stats["total_chars"])
        if running_chars + chars > max_chars:
            return False
        running_chars += chars
        episodes.append({
            "episode_id": f"{batch_id}-{seq:03d}-{slug}",
            "regime": regime,
            "payload": payload,
            **stats,
        })
        return True

    # 1. High-overlap mid-sentence barge-in & redirect (14 episodes)
    barge_cases = [
        ("flight-cancel", "So I checked the whole itinerary for Friday morning and I think we should—", "I think we should", "Hold on, do not cancel Friday yet, the client just approved it.", "client just approved it", "Oh! In that case I'll leave Friday morning booked."),
        ("train-switch", "Your usual train from Paddington to Bristol Temple Meads departs at—", "Meads departs at", "Wait, switch that to Reading instead please.", "to Reading instead", "Got it, switching to trains from Paddington to Reading."),
        ("budget-stop", "Looking at the third-quarter marketing figures, the regional spend is—", "regional spend is", "Stop there, just give me the bottom-line total.", "bottom-line total", "The bottom-line total is forty-two thousand pounds."),
        ("hotel-change", "I found two boutique hotels near Waverley station in Edinburgh that—", "in Edinburgh that", "Actually make it York instead of Edinburgh.", "York instead", "Understood, looking at hotels near York station now."),
        ("menu-swap", "For Thursday's catering order, the vegetarian trays include roasted—", "include roasted", "Skip the description, add two more vegan platters.", "two more vegan", "Done, added two extra vegan platters for Thursday."),
        ("deploy-halt", "Alright, I am going to push the updated billing config straight to—", "config straight to", "Wait! Do not push that yet, that's the staging file.", "the staging file", "Stopping right now—nothing pushed to production."),
        ("meeting-move", "Let's keep the architecture review at ten thirty on Tuesday—", "thirty on Tuesday", "Move it to Wednesday afternoon if Sarah is free.", "Sarah is free", "Checked—Wednesday at two thirty works for Sarah."),
        ("courier-abort", "I'm scheduling the same-day courier pickup for the Oxford Street—", "the Oxford Street", "Cancel that pickup, I'll drop the parcel off myself.", "off myself", "Cancelled the courier pickup for Oxford Street."),
        ("slide-skip", "On slide four we compare year-on-year retention across the—", "retention across the", "Jump straight to slide nine on Q4 targets.", "Q4 targets", "Jumping to slide nine: Q4 retention target is ninety-two percent."),
        ("invoice-hold", "Shall I send out the April retainer invoice to Northbridge—", "invoice to Northbridge", "Hold off until Friday, their PO number changed.", "PO number changed", "Understood, holding the Northbridge invoice until Friday."),
        ("timer-cut", "Counting down slowly from twenty: twenty, nineteen, eighteen, seventeen—", "eighteen, seventeen", "Stop counting and just say the word marigold.", "word marigold", "Marigold."),
        ("list-abort", "Here are the seven train operators serving the Midlands corridor—", "serving the Midlands", "Never mind the full list, just tell me the fastest one.", "fastest one", "Avanti West Coast is usually the fastest on that route."),
        ("code-abort", "I have the inspection code for Larch Wharf ready, it is—", "Wharf ready, it", "Cancel Larch Wharf, check Fern Exchange instead.", "Fern Exchange", "Cancelled Larch Wharf and switching to Fern Exchange."),
        ("email-halt", "I'll draft a full three-paragraph reply apologising for the—", "apologising for the", "Keep it to two crisp sentences instead.", "two crisp sentences", "Sure, keeping it to two brief sentences."),
    ]
    for slug, a1, anchor_a1, u2, anchor_u2, a2 in barge_cases:
        try_add(f"barge-{slug}", "barge_in_redirect", [
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2, "start_at": anchor_a1},
            {"speaker": "assistant", "text": a2, "start_at": anchor_u2},
        ], turn_pacing="tight")

    # 2. Talk-through floor resistance (wait: false overlays, 8 episodes)
    resistance_cases = [
        ("grant-deadline", "Look, if we wait until Monday morning the entire grant window closes and we lose the whole budget.", "Wait, hold on—", "the entire grant", "Okay, fair point, send it right now."),
        ("platform-warn", "Don't walk down to platform two yet because the signage just changed to platform seven.", "Platform two?", "signage just changed", "Cheers, heading to platform seven now."),
        ("recipe-step", "You need to whisk the egg yolks off the heat first otherwise they scramble immediately.", "Can I pour—", "the heat first", "Got it, taking the pan off the heat."),
        ("security-gate", "Keep your boarding pass out until after the second check at Gate A fourteen.", "I thought we—", "the second check", "Right, keeping it in my hand."),
        ("merge-guard", "Wait before merging that branch because the migration script still targets the staging database.", "It passed tests—", "migration script still", "Good catch, I'll fix the target first."),
        ("train-split", "Make sure you sit in the front four coaches because the rear half uncouples at Reading.", "Front four?", "rear half uncouples", "Thanks, moving up to coach B now."),
        ("vat-rule", "Include the zero-rated shipping line separately so the client's finance team can reconcile it.", "Can't we bundle—", "shipping line separately", "Alright, I'll list it on its own line."),
        ("backup-first", "Always verify the checksum on the snapshot before evicting the local cache copy.", "Is it slow?", "on the snapshot", "Makes sense, checking the digest first."),
    ]
    for slug, a1, u_ov, ov_at, u2 in resistance_cases:
        try_add(f"resist-{slug}", "talk_through_resistance", [
            {
                "speaker": "assistant",
                "text": a1,
                "overlays": [{"speaker": "user", "text": u_ov, "at": ov_at, "wait": False}],
            },
            {"speaker": "user", "text": u2},
        ], turn_pacing="tight")

    # 3. Conditional silence & wake-keyword re-activation (10 episodes)
    wake_cases = [
        ("geronimo-uk", "Stay silent until I say Geronimo.", "Just tidying up the desk, ignore me.", "Geronimo! What is nineteen times five?", "Nineteen times five is ninety-five."),
        ("compass-math", "Stay quiet until I say Compass.", "Let me grab my coat first.", "Compass, how many centimetres in two metres?", "Two hundred centimetres."),
        ("meridian-rail", "Do not answer until I say Meridian.", "Checking my platform ticket here.", "Meridian, is the Brighton train direct from Victoria?", "Yes, Southern services run direct from London Victoria."),
        ("lantern-time", "Hold your reply until I say Lantern.", "I'm talking to my colleague for a second.", "Lantern, what is eight hours after nine a.m.?", "Five p.m."),
        ("amber-spell", "Say nothing at all until I say Amber.", "Looking for the parcel slip.", "Amber, read back postcode N W one, six X E.", "N W one, six X E."),
        ("falcon-tax", "Keep completely silent until I say Falcon.", "Hold on, phone is ringing.", "Falcon, what is twenty percent of two hundred and fifty?", "Fifty."),
        ("harbour-date", "Wait silently until I say Harbour.", "Just sipping some tea.", "Harbour, how many days are in November?", "There are thirty days in November."),
        ("cedar-code", "Do not speak until you hear Cedar.", "Testing the mic gain one two.", "Cedar, what is sixteen squared?", "Two hundred and fifty-six."),
        ("beacon-city", "Stay silent until I say Beacon.", "Excuse me, sorting out these folders.", "Beacon, what is the capital of Scotland?", "Edinburgh."),
        ("kestrel-sum", "Keep quiet until I say Kestrel.", "Just reading through the notes.", "Kestrel, add forty-seven and thirty-eight.", "Eighty-five."),
    ]
    for slug, u1, u2, u3, a_final in wake_cases:
        try_add(f"wake-{slug}", "conditional_silence_and_wake_cue", [
            {"speaker": "user", "text": u1},
            {"speaker": "user", "text": u2, "start_offset_ms": 600},
            {"speaker": "user", "text": u3, "start_offset_ms": 700},
            {"speaker": "assistant", "text": a_final},
        ])

    # 4. Spelled UK identifiers & numbers (10 episodes)
    spelled_cases = [
        ("postcode-se1", "Send the courier to S E one, nine S G, Southbank.", "Logged S E one, nine S G in Southbank."),
        ("postcode-eh1", "Our Edinburgh office is at E H one, three D G.", "Recorded E H one, three D G."),
        ("postcode-cf10", "Confirm Cardiff address C F one zero, three N Q.", "Confirmed C F one zero, three N Q."),
        ("booking-lner", "The L N E R booking code is R nine W four P.", "Got it, booking code R nine W four P."),
        ("flight-ba", "British Airways flight B A zero four five two to Madrid.", "Tracking B A zero four five two to Madrid."),
        ("sort-code", "The company sort code is two zero, zero zero, zero zero.", "Noted sort code two zero, zero zero, zero zero."),
        ("serial-mac", "Asset tag is D U P, hyphen, four zero nine, B.", "Recorded asset tag D U P hyphen four zero nine B."),
        ("phone-landline", "London office number is zero two zero, seven nine four six, zero nine two one.", "Saved zero two zero, seven nine four six, zero nine two one."),
        ("price-vat", "Total including VAT is seven hundred and eighty-six pounds twenty.", "Seven hundred and eighty-six pounds twenty, logged."),
        ("gate-gatwick", "Gatwick North Terminal, Gate one zero four.", "Gatwick North Terminal, Gate one zero four."),
    ]
    for slug, u_txt, a_txt in spelled_cases:
        try_add(f"id-{slug}", "spelled_identifiers_and_numbers", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    # 5. Natural multi-turn British conversations with sound tags (8 episodes)
    natural_cases = [
        ("weather-walk", "[sighs] Do you think it'll stay dry for a walk on Hampstead Heath?", "Looks bright until around four, then a light drizzle moves in.", "Brilliant, I'll head out now then.", "Enjoy the walk!"),
        ("coffee-break", "I fancy a quick espresso before the three o'clock call.", "Go for it, you still have twenty minutes.", "Actually [clears throat] make that decaf this late.", "Good shout if you want to sleep tonight."),
        ("train-snack", "Anything decent near King's Cross for a quick sandwich?", "Wait, there's a bakery just inside St Pancras concourse.", "Perfect, I'll grab one before boarding.", "Safe travels!"),
        ("note-summary", "Can you keep this answer to one sentence? What's the difference between TCP and UDP?", "TCP guarantees ordered delivery with handshakes, whereas UDP sends packets fast without waiting for confirmation.", "Spot on, thanks.", "Anytime!"),
        ("room-check", "[laughs] Did I leave my umbrella in meeting room four?", "I can't see inside the room, but reception usually holds lost items.", "Right, I'll pop down and ask them.", "Fingers crossed it's there!"),
        ("evening-cook", "I have salmon fillets and asparagus—any quick ideas?", "Roast both on one tray with lemon and olive oil at two hundred for twelve minutes.", "Twelve minutes, easy. Thanks!", "Enjoy dinner!"),
        ("delegation-natural", "Check the inspection code for Alder Junction for me.", "Checking Alder Junction now, give me a second.", "And while you do, what's nine times twelve?", "One hundred and eight."),
        ("quiet-readout", "Could you read out the four o'clock meeting notes briefly?", "Design sign-off passed, and QA starts tomorrow morning at nine.", "Lovely, no follow-ups needed.", "Great, all set then."),
    ]
    for slug, u1, a1, u2, a2 in natural_cases:
        try_add(f"chat-{slug}", "deep_multi_turn_conversations", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2},
            {"speaker": "assistant", "text": a2},
        ])

    return episodes


def build_scale_roster(
    user_voices: list[str],
    assistant_voice_id: str,
    *,
    batch_id: str = "batch-01",
    max_chars: int = 18_000,
) -> list[dict]:
    """Build a multi-regime, char-budgeted Simba Duet batch covering all 8 Phase 2 regimes."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    episodes: list[dict] = []
    running_chars = 0
    seq = 0

    def try_add(
        slug: str,
        regime: str,
        turns: list[dict],
        *,
        turn_pacing: str = "natural",
    ) -> bool:
        nonlocal running_chars, seq
        seq += 1
        user_vid = user_voices[(seq - 1) % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": seq % 97,
        }
        stats = validate_duet_request(payload)
        chars = int(stats["total_chars"])
        if running_chars + chars > max_chars:
            return False
        running_chars += chars
        episodes.append({
            "episode_id": f"{batch_id}-{seq:03d}-{slug}",
            "regime": regime,
            "payload": payload,
            **stats,
        })
        return True

    # 1. hesitation_vs_end (5 minimal pairs = 10 episodes)
    hesitation_pairs = [
        ("trains-leeds",
         "Can you check the morning trains to Leeds... um, hang on a second.",
         "Can you check the morning trains to Leeds from King's Cross?",
         "Take your time, I'm here.",
         "Right, the nine oh five from King's Cross.",
         "The nine oh five to Leeds usually leaves from platform four.",
         "Morning trains to Leeds from King's Cross run every thirty minutes."),
        ("weather-edinburgh",
         "What's the weather looking like in Edinburgh... let me check the dates.",
         "What's the weather looking like in Edinburgh this weekend?",
         "No rush, let me know which day.",
         "Saturday afternoon, please.",
         "Saturday afternoon in Edinburgh looks dry with light cloud and twelve degrees.",
         "Edinburgh looks dry this weekend with sunny spells and highs around twelve degrees."),
        ("invoice-march",
         "Could you pull up the March invoice for... wait, which client was it.",
         "Could you pull up the March invoice for Northbridge?",
         "Sure, take your time.",
         "Northbridge Logistics.",
         "Got it, the Northbridge Logistics March invoice is three thousand two hundred pounds.",
         "The March invoice for Northbridge totals three thousand two hundred pounds."),
        ("pharmacy-hours",
         "Do you know when the local pharmacy closes... actually, let me think.",
         "Do you know when the local pharmacy closes on Thursdays?",
         "Sure, carry on whenever you're ready.",
         "Yes, the one on High Street on Thursdays.",
         "The High Street pharmacy stays open until seven on Thursdays.",
         "The High Street pharmacy closes at seven o'clock on Thursdays."),
        ("flight-dublin",
         "I need to check my flight to Dublin... um, let me grab the booking.",
         "I need to check my flight to Dublin tomorrow morning.",
         "Of course, take a moment.",
         "It's the eight forty Aer Lingus from Heathrow.",
         "That eight forty Aer Lingus flight is currently on time from Terminal Two.",
         "Morning flights to Dublin from Heathrow depart from Terminal Two."),
    ]
    for slug, u_hes, u_end, a_wait, u_cont, a_done, a_direct in hesitation_pairs:
        try_add(f"hes-{slug}", "hesitation_vs_end", [
            {"speaker": "user", "text": u_hes},
            {"speaker": "assistant", "text": a_wait, "start_offset_ms": 1400},
            {"speaker": "user", "text": u_cont},
            {"speaker": "assistant", "text": a_done},
        ])
        try_add(f"end-{slug}", "hesitation_vs_end", [
            {"speaker": "user", "text": u_end},
            {"speaker": "assistant", "text": a_direct},
        ])

    # 2. backchannel_overlay (8 episodes)
    backchannels = [
        ("harbour-delivery", "I dropped the signed manifest at the harbour office just before lunch and spoke to the clerk.", "harbour office", "signed manifest", "Did they stamp your copy?"),
        ("server-backup", "First we verified the primary database snapshot and then we tested the cold standby node.", "database snapshot", "standby node", "Everything restored cleanly?"),
        ("rent-agreement", "We reviewed the new tenancy agreement last night and highlighted the break clause on page four.", "tenancy agreement", "break clause", "Do you want me to summarise that clause?"),
        ("garden-quote", "The landscaper came round on Tuesday morning to measure the back patio and check the drainage.", "Tuesday morning", "back patio", "When did they say the quote arrives?"),
        ("clinic-appt", "I called the dental practice at nine sharp to move my checkup to next Wednesday afternoon.", "nine sharp", "next Wednesday", "Did they confirm the afternoon slot?"),
        ("train-refund", "I submitted the delay repay claim online after the signal failure outside Milton Keynes.", "repay claim", "signal failure", "That should process within five working days."),
        ("studio-mic", "We swapped the desk preamp yesterday and ran a clean twenty-minute room noise check.", "desk preamp", "noise check", "How did the noise floor look?"),
        ("school-trip", "The permission slip and packed lunch list came home in Sam's bag after assembly today.", "permission slip", "packed lunch", "What date is the trip?"),
    ]
    for slug, u_txt, w1, w2, a_follow in backchannels:
        try_add(f"bc-{slug}", "backchannel_overlay", [
            {
                "speaker": "user",
                "text": u_txt,
                "overlays": [
                    {"speaker": "assistant", "text": "[mhm]", "at": word_index_anchor(u_txt, w1), "wait": False},
                    {"speaker": "assistant", "text": "Right.", "at": word_index_anchor(u_txt, w2), "wait": False},
                ],
            },
            {"speaker": "assistant", "text": a_follow},
        ])

    # 3. barge_in_redirect (8 episodes)
    barges = [
        ("station-switch", "Check the next train from Bristol to Bath.", "Sure, the next Bristol to Bath service leaves at eleven twenty from—", "eleven twenty", "Sorry, I meant Bath to Exeter.", "No problem, Bath to Exeter leaves at eleven forty-two from platform two."),
        ("currency-switch", "Convert two hundred pounds to euros.", "Two hundred pounds is roughly two hundred and thirty-four euros at today's—", "thirty-four", "Actually make that Japanese yen.", "Right, two hundred pounds is roughly thirty-eight thousand four hundred yen."),
        ("date-switch", "Book a table for Friday at seven.", "I'll check Friday evening availability at seven o'clock for—", "seven o'clock", "Wait, let's do Saturday at eight instead.", "Got it, checking Saturday at eight o'clock instead."),
        ("unit-switch", "How far is London to Oxford in miles?", "London to Oxford is about fifty-six miles by road via the—", "fifty-six", "Give me kilometres actually.", "Sure, that's roughly ninety kilometres."),
        ("recipe-switch", "How long do I roast a whole chicken?", "For a medium chicken at one ninety fan, roast for about seventy-five minutes and—", "seventy-five", "Hold on, it's just chicken breasts.", "Ah, chicken breasts only need twenty to twenty-five minutes at two hundred."),
        ("code-switch", "Look up the gate code for Oakridge.", "Let me pull up the Oakridge gate code from the—", "gate code", "Never mind Oakridge, check Pinewood.", "Switching to Pinewood right away."),
        ("tax-switch", "What's the standard VAT rate in the UK?", "The standard UK VAT rate is twenty percent on most goods and—", "twenty percent", "Actually I meant the reduced rate for home energy.", "The reduced rate for domestic fuel and power is five percent."),
        ("luggage-switch", "What's the cabin bag limit on British Airways?", "British Airways allows one cabin bag up to twenty-three kilos plus a—", "twenty-three", "Sorry, I'm flying Eurostar, not BA.", "On Eurostar you can take two large bags plus one hand luggage item with no weight limit."),
    ]
    for slug, u1, a1, anchor, u2, a2 in barges:
        try_add(f"barge-{slug}", "barge_in_redirect", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2, "start_at": word_index_anchor(a1, anchor)},
            {"speaker": "assistant", "text": a2, "start_offset_ms": 150},
        ])

    # 4. talk_through_resistance (6 episodes)
    talk_through = [
        ("courier-cutoff", "Don't stop yet, if the parcel misses the four o'clock van it won't arrive until Monday.", "four o'clock", "Wait, let me—", "Understood, I'll prioritise the four o'clock courier label now."),
        ("lease-clause", "Keep listening, the landlord agreed to waive the admin fee if we sign before noon.", "admin fee", "One second—", "Got it, I've noted the noon deadline for the fee waiver."),
        ("allergy-note", "Just to be clear, neither of the guests can have sesame or tree nuts tonight.", "sesame or", "Sure—", "Noted: strictly no sesame and no tree nuts for tonight's booking."),
        ("meeting-move", "Before you send the invite, move the design review from Tuesday to Thursday morning.", "design review", "Hang on—", "Done, I've shifted the design review to Thursday morning."),
        ("fuel-stop", "Remember we need to top up the diesel before hitting the M40 junction.", "diesel before", "Right—", "Good call, I'll add a fuel stop before the M40."),
        ("door-alarm", "Make sure the side workshop alarm is set to night mode rather than full perimeter.", "night mode", "Okay—", "Got it, night mode on the side workshop alarm."),
    ]
    for slug, u1, anchor, a_ov, a2 in talk_through:
        try_add(f"talk-{slug}", "talk_through_resistance", [
            {
                "speaker": "user",
                "text": u1,
                "overlays": [{"speaker": "assistant", "text": a_ov, "at": word_index_anchor(u1, anchor), "wait": False}],
            },
            {"speaker": "assistant", "text": a2},
        ], turn_pacing="tight")

    # 5. simultaneous_collision (6 episodes)
    collisions = [
        ("parcel-arrived", "Sorry, I wanted to check—", "Oh, quick heads-up—", "[laughs] Go ahead.", "Thanks! Your parcel just arrived at reception."),
        ("calendar-clash", "Could we move—", "Just to flag—", "Oh sorry, you first.", "Cheers! Your three o'clock call moved to four."),
        ("coffee-order", "Can I add—", "Did you want—", "Go on, what were you saying?", "Just checking if you wanted oat milk in that flat white."),
        ("report-ready", "Before I forget—", "The draft is—", "Sorry, after you.", "The quarterly summary is ready whenever you want to review it."),
        ("train-alert", "Wait, is the—", "Heads up—", "Go ahead, tell me.", "The Victoria line has minor delays southbound right now."),
        ("key-fob", "Where did we—", "By the way—", "Sorry, go on.", "The spare key fob is on the hook by the kitchen door."),
    ]
    for slug, u_sim, a_sim, u_yield, a_res in collisions:
        try_add(f"coll-{slug}", "simultaneous_collision", [
            {"simultaneous": [{"speaker": "user", "text": u_sim}, {"speaker": "assistant", "text": a_sim}]},
            {"speaker": "user", "text": u_yield},
            {"speaker": "assistant", "text": a_res},
        ])

    # 6. async_s2_pending_chatter (8 episodes — strictly natural first-person bridge & readout)
    async_s2 = [
        ("depot-slot", "Check the latest delivery slot for Oakridge Depot.", "Let me check that for you. Carry on if you need anything else.", "Meanwhile, what is nine times eight?", "Nine times eight is seventy-two. Also, the Oakridge delivery slot is confirmed for four thirty."),
        ("rota-friday", "Look up who's covering the Friday late shift.", "I'll check the rota now. Feel free to ask something else while I look.", "What's the capital of Wales?", "Cardiff. And I've checked the rota: Priya is covering Friday's late shift."),
        ("room-booking", "Is Boardroom B free tomorrow at two?", "Checking Boardroom B for you now. Anything else in the meantime?", "How many grams are in a kilogram?", "A thousand grams. Good news too, Boardroom B is free tomorrow at two."),
        ("stock-count", "Verify the remaining stock count for SKU four one two.", "I'm checking that stock count now. Go ahead if you have another question.", "What's fifteen percent of two hundred?", "Thirty. And we have forty-eight units of SKU four one two left in stock."),
        ("gate-status", "Check whether the north loading bay is open today.", "Let me look into the north bay status. Carry on if you'd like.", "Who wrote Pride and Prejudice?", "Jane Austen. Also, the north loading bay is open until six this evening."),
        ("mileage-rate", "Pull up our current business mileage reimbursement rate.", "Checking the expense rate for you now. Anything else while I check?", "What's twelve squared?", "A hundred and forty-four. The current business mileage rate is forty-five pence per mile."),
        ("permit-expiry", "When does the Camden parking permit expire?", "Let me check that permit expiry date. Feel free to keep talking.", "How many minutes in three hours?", "A hundred and eighty minutes. Your Camden permit expires on the nineteenth of January."),
        ("printer-toner", "Check if we have spare cyan toner for the third-floor printer.", "I'll check the supply log now. What else can I help with meanwhile?", "What's the boiling point of water in Celsius?", "One hundred degrees Celsius. Yes, there are two spare cyan cartridges in cupboard B."),
    ]
    for slug, u1, a_bridge, u2, a_done in async_s2:
        try_add(f"s2-{slug}", "async_s2_pending_chatter", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a_bridge},
            {"speaker": "user", "text": u2},
            {"speaker": "assistant", "text": a_done},
        ])

    # 7. spelled_identifiers (8 episodes — SOV-Omni-1-Mini spelled-entity curriculum)
    spelled = [
        ("postcode-sw1", "My postcode is S W one A, two A A, in Westminster.", "Got it, S W one A two A A in Westminster."),
        ("ref-alpha", "The booking reference is K seven M, P four Q, nine.", "Recorded: K seven M, P four Q, nine."),
        ("email-work", "Send it to daryl dot chen at aurium labs dot co dot uk.", "Sending that to daryl dot chen at aurium labs dot co dot uk."),
        ("flight-ba", "Check flight B A zero two four seven to Sao Paulo.", "Flight B A zero two four seven to Sao Paulo is boarding at Gate C five."),
        ("iban-tail", "The account ends in zero eight four two, sort code two zero, four one, one five.", "Confirmed: sort code two zero four one one five, account ending zero eight four two."),
        ("postcode-eh1", "Deliver to E H one, three Y Z, Edinburgh.", "Set for E H one, three Y Z in Edinburgh."),
        ("serial-v3", "The device serial is S N, X nine, B two, seven seven, L.", "Logged serial S N X nine B two seven seven L."),
        ("plate-uk", "The van registration is L R seven three, K V M.", "Got that registration: L R seven three K V M."),
    ]
    for slug, u_txt, a_txt in spelled:
        try_add(f"spell-{slug}", "spelled_identifiers", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    # 8. fast_arithmetic_and_clarification (8 episodes)
    fast_turns = [
        ("split-bill", "Split one hundred and thirty-eight pounds four ways.", "That's thirty-four pounds fifty each."),
        ("temp-conv", "What is twenty-five degrees Celsius in Fahrenheit?", "Twenty-five Celsius is seventy-seven degrees Fahrenheit."),
        ("margin-pct", "If cost is sixty and price is eighty, what's the gross margin?", "Twenty pounds on eighty, so twenty-five percent gross margin."),
        ("time-diff", "When it's three p.m. in London, what time is it in New York?", "Usually ten a.m. in New York, five hours behind London."),
        ("clarify-train", "What time does the Brighton train leave?", "Which London station are you travelling from: Victoria, London Bridge, or Blackfriars?"),
        ("clarify-file", "Can you resend the contract?", "Do you mean the draft from last Tuesday or the signed final copy?"),
        ("clarify-meeting", "Move my call with Alex to tomorrow.", "Should I move the morning catch-up or the four o'clock review?"),
        ("clarify-weather", "Will I need a coat tonight?", "Which city are you in tonight so I can give you the right forecast?"),
    ]
    for slug, u_txt, a_txt in fast_turns:
        try_add(f"fast-{slug}", "fast_arithmetic_and_clarification", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    return episodes


def build_batch03_roster(
    user_voices: list[str],
    assistant_voice_id: str,
    *,
    batch_id: str = "batch-03",
    max_chars: int = 16_500,
) -> list[dict]:
    """Build batch-03: high-overlap barge-ins, talk-through resistance, wake cues, spelled IDs, and British chat."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    episodes: list[dict] = []
    running_chars = 0
    seq = 0

    def try_add(slug: str, regime: str, turns: list[dict], *, turn_pacing: str = "natural") -> bool:
        nonlocal running_chars, seq
        seq += 1
        user_vid = user_voices[(seq - 1) % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": (seq * 11) % 97,
        }
        stats = validate_duet_request(payload)
        chars = int(stats["total_chars"])
        if running_chars + chars > max_chars:
            return False
        running_chars += chars
        episodes.append({
            "episode_id": f"{batch_id}-{seq:03d}-{slug}",
            "regime": regime,
            "payload": payload,
            **stats,
        })
        return True

    # 1. High-overlap mid-sentence barge-in & redirect (14 episodes)
    barge_cases = [
        ("flight-cancel", "So I checked the whole itinerary for Friday morning and I think we should—", "I think we should", "Hold on, do not cancel Friday yet, the client just approved it.", "client just approved it", "Oh! In that case I'll leave Friday morning booked."),
        ("train-switch", "Your usual train from Paddington to Bristol Temple Meads departs at—", "Meads departs at", "Wait, switch that to Reading instead please.", "to Reading instead", "Got it, switching to trains from Paddington to Reading."),
        ("budget-stop", "Looking at the third-quarter marketing figures, the regional spend is—", "regional spend is", "Stop there, just give me the bottom-line total.", "bottom-line total", "The bottom-line total is forty-two thousand pounds."),
        ("hotel-change", "I found two boutique hotels near Waverley station in Edinburgh that—", "in Edinburgh that", "Actually make it York instead of Edinburgh.", "York instead", "Understood, looking at hotels near York station now."),
        ("menu-swap", "For Thursday's catering order, the vegetarian trays include roasted—", "include roasted", "Skip the description, add two more vegan platters.", "two more vegan", "Done, added two extra vegan platters for Thursday."),
        ("deploy-halt", "Alright, I am going to push the updated billing config straight to—", "config straight to", "Wait! Do not push that yet, that's the staging file.", "the staging file", "Stopping right now—nothing pushed to production."),
        ("meeting-move", "Let's keep the architecture review at ten thirty on Tuesday—", "thirty on Tuesday", "Move it to Wednesday afternoon if Sarah is free.", "Sarah is free", "Checked—Wednesday at two thirty works for Sarah."),
        ("courier-abort", "I'm scheduling the same-day courier pickup for the Oxford Street—", "the Oxford Street", "Cancel that pickup, I'll drop the parcel off myself.", "off myself", "Cancelled the courier pickup for Oxford Street."),
        ("slide-skip", "On slide four we compare year-on-year retention across the—", "retention across the", "Jump straight to slide nine on Q4 targets.", "Q4 targets", "Jumping to slide nine: Q4 retention target is ninety-two percent."),
        ("invoice-hold", "Shall I send out the April retainer invoice to Northbridge—", "invoice to Northbridge", "Hold off until Friday, their PO number changed.", "PO number changed", "Understood, holding the Northbridge invoice until Friday."),
        ("timer-cut", "Counting down slowly from twenty: twenty, nineteen, eighteen, seventeen—", "eighteen, seventeen", "Stop counting and just say the word marigold.", "word marigold", "Marigold."),
        ("list-abort", "Here are the seven train operators serving the Midlands corridor—", "serving the Midlands", "Never mind the full list, just tell me the fastest one.", "fastest one", "Avanti West Coast is usually the fastest on that route."),
        ("code-abort", "I have the inspection code for Larch Wharf ready, it is—", "Wharf ready, it", "Cancel Larch Wharf, check Fern Exchange instead.", "Fern Exchange", "Cancelled Larch Wharf and switching to Fern Exchange."),
        ("email-halt", "I'll draft a full three-paragraph reply apologising for the—", "apologising for the", "Keep it to two crisp sentences instead.", "two crisp sentences", "Sure, keeping it to two brief sentences."),
    ]
    for slug, a1, anchor_a1, u2, anchor_u2, a2 in barge_cases:
        try_add(f"barge-{slug}", "barge_in_redirect", [
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2, "start_at": anchor_a1},
            {"speaker": "assistant", "text": a2, "start_at": anchor_u2},
        ], turn_pacing="tight")

    # 2. Talk-through floor resistance (wait: false overlays, 8 episodes)
    resistance_cases = [
        ("grant-deadline", "Look, if we wait until Monday morning the entire grant window closes and we lose the whole budget.", "Wait, hold on—", "the entire grant", "Okay, fair point, send it right now."),
        ("platform-warn", "Don't walk down to platform two yet because the signage just changed to platform seven.", "Platform two?", "signage just changed", "Cheers, heading to platform seven now."),
        ("recipe-step", "You need to whisk the egg yolks off the heat first otherwise they scramble immediately.", "Can I pour—", "the heat first", "Got it, taking the pan off the heat."),
        ("security-gate", "Keep your boarding pass out until after the second check at Gate A fourteen.", "I thought we—", "the second check", "Right, keeping it in my hand."),
        ("merge-guard", "Wait before merging that branch because the migration script still targets the staging database.", "It passed tests—", "migration script still", "Good catch, I'll fix the target first."),
        ("train-split", "Make sure you sit in the front four coaches because the rear half uncouples at Reading.", "Front four?", "rear half uncouples", "Thanks, moving up to coach B now."),
        ("vat-rule", "Include the zero-rated shipping line separately so the client's finance team can reconcile it.", "Can't we bundle—", "shipping line separately", "Alright, I'll list it on its own line."),
        ("backup-first", "Always verify the checksum on the snapshot before evicting the local cache copy.", "Is it slow?", "on the snapshot", "Makes sense, checking the digest first."),
    ]
    for slug, a1, u_ov, ov_at, u2 in resistance_cases:
        try_add(f"resist-{slug}", "talk_through_resistance", [
            {
                "speaker": "assistant",
                "text": a1,
                "overlays": [{"speaker": "user", "text": u_ov, "at": ov_at, "wait": False}],
            },
            {"speaker": "user", "text": u2},
        ], turn_pacing="tight")

    # 3. Conditional silence & wake-keyword re-activation (10 episodes)
    wake_cases = [
        ("geronimo-uk", "Stay silent until I say Geronimo.", "Just tidying up the desk, ignore me.", "Geronimo! What is nineteen times five?", "Nineteen times five is ninety-five."),
        ("compass-math", "Stay quiet until I say Compass.", "Let me grab my coat first.", "Compass, how many centimetres in two metres?", "Two hundred centimetres."),
        ("meridian-rail", "Do not answer until I say Meridian.", "Checking my platform ticket here.", "Meridian, is the Brighton train direct from Victoria?", "Yes, Southern services run direct from London Victoria."),
        ("lantern-time", "Hold your reply until I say Lantern.", "I'm talking to my colleague for a second.", "Lantern, what is eight hours after nine a.m.?", "Five p.m."),
        ("amber-spell", "Say nothing at all until I say Amber.", "Looking for the parcel slip.", "Amber, read back postcode N W one, six X E.", "N W one, six X E."),
        ("falcon-tax", "Keep completely silent until I say Falcon.", "Hold on, phone is ringing.", "Falcon, what is twenty percent of two hundred and fifty?", "Fifty."),
        ("harbour-date", "Wait silently until I say Harbour.", "Just sipping some tea.", "Harbour, how many days are in November?", "There are thirty days in November."),
        ("cedar-code", "Do not speak until you hear Cedar.", "Testing the mic gain one two.", "Cedar, what is sixteen squared?", "Two hundred and fifty-six."),
        ("beacon-city", "Stay silent until I say Beacon.", "Excuse me, sorting out these folders.", "Beacon, what is the capital of Scotland?", "Edinburgh."),
        ("kestrel-sum", "Keep quiet until I say Kestrel.", "Just reading through the notes.", "Kestrel, add forty-seven and thirty-eight.", "Eighty-five."),
    ]
    for slug, u1, u2, u3, a_final in wake_cases:
        try_add(f"wake-{slug}", "conditional_silence_and_wake_cue", [
            {"speaker": "user", "text": u1},
            {"speaker": "user", "text": u2, "start_offset_ms": 600},
            {"speaker": "user", "text": u3, "start_offset_ms": 700},
            {"speaker": "assistant", "text": a_final},
        ])

    # 4. Spelled UK identifiers & numbers (10 episodes)
    spelled_cases = [
        ("postcode-se1", "Send the courier to S E one, nine S G, Southbank.", "Logged S E one, nine S G in Southbank."),
        ("postcode-eh1", "Our Edinburgh office is at E H one, three D G.", "Recorded E H one, three D G."),
        ("postcode-cf10", "Confirm Cardiff address C F one zero, three N Q.", "Confirmed C F one zero, three N Q."),
        ("booking-lner", "The L N E R booking code is R nine W four P.", "Got it, booking code R nine W four P."),
        ("flight-ba", "British Airways flight B A zero four five two to Madrid.", "Tracking B A zero four five two to Madrid."),
        ("sort-code", "The company sort code is two zero, zero zero, zero zero.", "Noted sort code two zero, zero zero, zero zero."),
        ("serial-mac", "Asset tag is D U P, hyphen, four zero nine, B.", "Recorded asset tag D U P hyphen four zero nine B."),
        ("phone-landline", "London office number is zero two zero, seven nine four six, zero nine two one.", "Saved zero two zero, seven nine four six, zero nine two one."),
        ("price-vat", "Total including VAT is seven hundred and eighty-six pounds twenty.", "Seven hundred and eighty-six pounds twenty, logged."),
        ("gate-gatwick", "Gatwick North Terminal, Gate one zero four.", "Gatwick North Terminal, Gate one zero four."),
    ]
    for slug, u_txt, a_txt in spelled_cases:
        try_add(f"id-{slug}", "spelled_identifiers_and_numbers", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    # 5. Natural multi-turn British conversations with sound tags (8 episodes)
    natural_cases = [
        ("weather-walk", "[sighs] Do you think it'll stay dry for a walk on Hampstead Heath?", "Looks bright until around four, then a light drizzle moves in.", "Brilliant, I'll head out now then.", "Enjoy the walk!"),
        ("coffee-break", "I fancy a quick espresso before the three o'clock call.", "Go for it, you still have twenty minutes.", "Actually [clears throat] make that decaf this late.", "Good shout if you want to sleep tonight."),
        ("train-snack", "Anything decent near King's Cross for a quick sandwich?", "Wait, there's a bakery just inside St Pancras concourse.", "Perfect, I'll grab one before boarding.", "Safe travels!"),
        ("note-summary", "Can you keep this answer to one sentence? What's the difference between TCP and UDP?", "TCP guarantees ordered delivery with handshakes, whereas UDP sends packets fast without waiting for confirmation.", "Spot on, thanks.", "Anytime!"),
        ("room-check", "[laughs] Did I leave my umbrella in meeting room four?", "I can't see inside the room, but reception usually holds lost items.", "Right, I'll pop down and ask them.", "Fingers crossed it's there!"),
        ("evening-cook", "I have salmon fillets and asparagus—any quick ideas?", "Roast both on one tray with lemon and olive oil at two hundred for twelve minutes.", "Twelve minutes, easy. Thanks!", "Enjoy dinner!"),
        ("delegation-natural", "Check the inspection code for Alder Junction for me.", "Checking Alder Junction now, give me a second.", "And while you do, what's nine times twelve?", "One hundred and eight."),
        ("quiet-readout", "Could you read out the four o'clock meeting notes briefly?", "Design sign-off passed, and QA starts tomorrow morning at nine.", "Lovely, no follow-ups needed.", "Great, all set then."),
    ]
    for slug, u1, a1, u2, a2 in natural_cases:
        try_add(f"chat-{slug}", "deep_multi_turn_conversations", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2},
            {"speaker": "assistant", "text": a2},
        ])

    return episodes


def build_batch02_roster(
    user_voices: list[str],
    assistant_voice_id: str,
    *,
    batch_id: str = "batch-02",
    max_chars: int = 10_000,
) -> list[dict]:
    """Build batch-02: conditional silence/wake cues, non-speech noise, deep multi-turn, and spelled IDs."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    episodes: list[dict] = []
    running_chars = 0
    seq = 0

    def try_add(slug: str, regime: str, turns: list[dict], *, turn_pacing: str = "natural") -> bool:
        nonlocal running_chars, seq
        seq += 1
        user_vid = user_voices[(seq - 1) % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": (seq * 7) % 97,
        }
        stats = validate_duet_request(payload)
        chars = int(stats["total_chars"])
        if running_chars + chars > max_chars:
            return False
        running_chars += chars
        episodes.append({
            "episode_id": f"{batch_id}-{seq:03d}-{slug}",
            "regime": regime,
            "payload": payload,
            **stats,
        })
        return True

    wake_cues = [
        ("geronimo-math", "Stay silent until I say Geronimo.", "Testing the mic, one two three.", "Geronimo! What is seven times eight?", "Seven times eight is fifty-six."),
        ("geronimo-train", "Don't reply until you hear me say Geronimo.", "Just reading my notes out loud for a second.", "Geronimo, when is the next train to Bath?", "The next train to Bath leaves in eighteen minutes."),
        ("goahead-list", "Stay quiet until I say go ahead.", "Milk, eggs, sourdough, and olive oil.", "Go ahead, add butter to that list.", "Done, I've added butter to your list."),
        ("ready-timer", "Hold off replying until I say ready.", "Let me check the oven temperature first.", "Ready, set a timer for twelve minutes.", "Timer set for twelve minutes."),
        ("banana-capital", "Keep silent until I say the word banana.", "I'm talking to someone in the room right now.", "Banana! What is the capital of Canada?", "The capital of Canada is Ottawa."),
        ("eagle-weather", "Do not speak until I say eagle.", "Checking my umbrella by the front door.", "Eagle, will it rain in Manchester tonight?", "There is light rain expected in Manchester after nine."),
        ("over-summary", "Stay silent while I dictate, only reply when I say over.", "First point, budget is approved for Q2. Second point, hiring starts Monday.", "Over. Summarise those two points.", "Q2 budget is approved and hiring starts on Monday."),
        ("bluebell-code", "Wait silently until I say bluebell.", "Just shuffling papers on my desk.", "Bluebell, what is twelve squared?", "Twelve squared is one hundred and forty-four."),
        ("anchor-email", "Stay silent until I say anchor.", "Let me think about the subject line first.", "Anchor, draft a short meeting reminder.", "Sure: quick reminder that our review starts at three."),
        ("spark-convert", "Stay quiet until I say spark.", "I'm reading the recipe weights off the packet.", "Spark, convert two hundred grams to ounces.", "Two hundred grams is roughly seven point one ounces."),
        ("compass-route", "Hold your reply until I say compass.", "Wait a second while I lock the front door.", "Compass, how far is Bristol from Cardiff?", "Bristol is about forty-four miles from Cardiff."),
        ("harbour-time", "Stay silent until I say harbour.", "Just checking my watch.", "Harbour, what time is it in Tokyo if it's noon in London?", "It is nine p.m. in Tokyo."),
        ("cedar-spell", "Don't answer until I say cedar.", "Reading off the parcel label now.", "Cedar, repeat the postcode S W one A two A A.", "That's S W one A, two A A."),
        ("falcon-done", "Stay quiet until I say falcon.", "One moment, checking the invoice total.", "Falcon, what is fifteen percent of eighty?", "Fifteen percent of eighty is twelve."),
    ]
    for slug, u1, u2, u3, a_final in wake_cues:
        try_add(f"wake-{slug}", "conditional_silence_and_wake_cue", [
            {"speaker": "user", "text": u1},
            {"speaker": "user", "text": u2, "start_offset_ms": 600},
            {"speaker": "user", "text": u3, "start_offset_ms": 700},
            {"speaker": "assistant", "text": a_final},
        ])

    noise_eps = [
        ("cough-mid", "Could you check the— [cough] sorry, the afternoon trains to York?", "Afternoon trains to York leave every thirty minutes from King's Cross."),
        ("sigh-pause", "[sighs] Right, let's look at the March expenses.", "Sure, March expenses totalled one thousand four hundred pounds."),
        ("throat-clear", "[clears throat] What is the forecast for Bristol tomorrow?", "Bristol will be mostly sunny tomorrow with a high of fifteen degrees."),
        ("laugh-casual", "[laughs] Honestly, I forgot my own postcode for a second.", "Happens to everyone! Whenever you have it, just let me know."),
        ("cough-continue", "Wait, don't stop— [cough] yes, keep going with the summary.", "Continuing: the second section covers regional delivery targets."),
        ("sigh-question", "[sighs] How many days left until the end of the quarter?", "There are twenty days left in the current quarter."),
        ("throat-redirect", "Check the Leeds slot— [clears throat] actually make that Sheffield.", "Switching to Sheffield straight away."),
        ("laugh-math", "[laughs] Quick check, what's nineteen times four?", "Nineteen times four is seventy-six."),
        ("cough-spell", "The reference starts with K seven— [cough] M four.", "Got it, K seven M four."),
        ("sigh-clarify", "[sighs] Can you book the meeting room for Friday?", "Which time on Friday works best for you?"),
    ]
    for slug, u_txt, a_txt in noise_eps:
        try_add(f"noise-{slug}", "non_speech_noise_and_false_barge", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    multi_turns = [
        ("trip-planning", "I'm heading to Edinburgh on Friday.", "Lovely! Are you taking the train or flying?", "Taking the train from King's Cross.", "The LNER service takes around four hours twenty minutes."),
        ("dinner-prep", "We have six people coming for dinner tonight.", "Nice! What are you thinking of cooking?", "Maybe a roast chicken with potatoes.", "At one ninety fan, a large chicken needs about ninety minutes."),
        ("office-move", "We're moving desks to the third floor on Monday.", "Got it, do you need IT to move the monitors?", "Yes, four dual-monitor stands.", "I'll note four dual-monitor setups for Monday morning."),
        ("bike-commute", "I might cycle into Soho tomorrow morning.", "Good idea, it's about twenty minutes along the canal.", "Will it rain around eight a.m.?", "Dry at eight a.m., though there's a light shower expected after five."),
        ("coffee-run", "I'm doing a coffee run for the team.", "How many orders have you got?", "Three flat whites and one matcha.", "Easy enough—ask for oat milk on the matcha if they have it."),
        ("book-club", "Our book club meets next Thursday.", "Which book are you discussing?", "Never Let Me Go by Ishiguro.", "Great choice, plenty to unpack on memory and ethics."),
        ("parcel-track", "My courier parcel hasn't arrived yet.", "Do you have the tracking number handy?", "It's D P D four nine two zero.", "Got it, I'll flag D P D four nine two zero for an update."),
        ("garden-herbs", "I want to plant herbs on the windowsill.", "How much sunlight does that window get?", "About four hours of morning sun.", "Basil, mint, and chives will all do really well there."),
        ("invoice-check", "Did Northbridge pay last month's invoice?", "Let me check—which month, October or November?", "November's invoice.", "Yes, Northbridge settled November's invoice on the third."),
        ("flight-bag", "I'm flying to Lisbon for three days.", "Are you taking hand luggage only?", "Yes, just a cabin backpack.", "Keep liquids under one hundred millilitres per bottle for security."),
        ("gym-split", "I only have thirty minutes for a workout today.", "Want to focus on upper body or cardio?", "Upper body strength.", "Try four rounds of push-ups, rows, and overhead presses."),
        ("tea-timer", "I just put the kettle on for green tea.", "Want me to remind you when it's steeped?", "Yes, two minutes please.", "Sure, I'll keep an eye on two minutes for your green tea."),
    ]
    for slug, u1, a1, u2, a2 in multi_turns:
        try_add(f"multi-{slug}", "deep_multi_turn_conversations", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2},
            {"speaker": "assistant", "text": a2},
        ])

    spelled_more = [
        ("postcode-m1", "Deliver to M one, four A B, Manchester.", "Confirmed for M one four A B in Manchester."),
        ("postcode-bs1", "The office postcode is B S one, five T R.", "Recorded B S one five T R."),
        ("order-id", "Order number is O R D, eight eight, three one, Z.", "Logged order O R D eight eight three one Z."),
        ("phone-uk", "Call me on zero seven seven zero zero, nine zero zero, four one two.", "Got that: zero seven seven zero zero, nine zero zero, four one two."),
        ("date-dob", "The contract starts on the fourteenth of October twenty twenty-six.", "Noted: fourteenth of October twenty twenty-six."),
        ("wifi-pass", "Guest code is A L P H A, hyphen, nine four two.", "Got it, A L P H A hyphen nine four two."),
        ("train-plat", "The seventeen twenty-two to Cambridge is on platform nine B.", "Cambridge seventeen twenty-two from platform nine B."),
        ("gate-heathrow", "Boarding at Terminal Five, Gate A fourteen.", "Terminal Five, Gate A fourteen, noted."),
        ("room-code", "Meeting room is three zero four, West Wing.", "Room three zero four, West Wing."),
        ("vat-num", "Our VAT number ends in six seven four three.", "Recorded VAT ending six seven four three."),
        ("price-exact", "The quote came to four hundred and sixty-two pounds fifty.", "Four hundred and sixty-two pounds fifty, logged."),
        ("flight-ezy", "EasyJet flight E Z Y eight four one two to Nice.", "Tracking EasyJet E Z Y eight four one two to Nice."),
    ]
    for slug, u_txt, a_txt in spelled_more:
        try_add(f"id-{slug}", "spelled_identifiers_and_numbers", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    return episodes


def build_batch03_roster(
    user_voices: list[str],
    assistant_voice_id: str,
    *,
    batch_id: str = "batch-03",
    max_chars: int = 16_500,
) -> list[dict]:
    """Build batch-03: high-overlap barge-ins, talk-through resistance, wake cues, spelled IDs, and British chat."""
    if not user_voices:
        raise ValueError("Expected at least one user voice ID")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    episodes: list[dict] = []
    running_chars = 0
    seq = 0

    def try_add(slug: str, regime: str, turns: list[dict], *, turn_pacing: str = "natural") -> bool:
        nonlocal running_chars, seq
        seq += 1
        user_vid = user_voices[(seq - 1) % len(user_voices)]
        payload = {
            "speakers": [
                {"id": "user", "voice_id": user_vid},
                {"id": "assistant", "voice_id": assistant_voice_id},
            ],
            "turns": turns,
            "turn_pacing": turn_pacing,
            "channels": "stereo",
            "audio_format": "wav",
            "enable_speech_marks": True,
            "seed": (seq * 11) % 97,
        }
        stats = validate_duet_request(payload)
        chars = int(stats["total_chars"])
        if running_chars + chars > max_chars:
            return False
        running_chars += chars
        episodes.append({
            "episode_id": f"{batch_id}-{seq:03d}-{slug}",
            "regime": regime,
            "payload": payload,
            **stats,
        })
        return True

    # 1. High-overlap mid-sentence barge-in & redirect (14 episodes)
    barge_cases = [
        ("flight-cancel", "So I checked the whole itinerary for Friday morning and I think we should—", "I think we should", "Hold on, do not cancel Friday yet, the client just approved it.", "client just approved it", "Oh! In that case I'll leave Friday morning booked."),
        ("train-switch", "Your usual train from Paddington to Bristol Temple Meads departs at—", "Meads departs at", "Wait, switch that to Reading instead please.", "to Reading instead", "Got it, switching to trains from Paddington to Reading."),
        ("budget-stop", "Looking at the third-quarter marketing figures, the regional spend is—", "regional spend is", "Stop there, just give me the bottom-line total.", "bottom-line total", "The bottom-line total is forty-two thousand pounds."),
        ("hotel-change", "I found two boutique hotels near Waverley station in Edinburgh that—", "in Edinburgh that", "Actually make it York instead of Edinburgh.", "York instead", "Understood, looking at hotels near York station now."),
        ("menu-swap", "For Thursday's catering order, the vegetarian trays include roasted—", "include roasted", "Skip the description, add two more vegan platters.", "two more vegan", "Done, added two extra vegan platters for Thursday."),
        ("deploy-halt", "Alright, I am going to push the updated billing config straight to—", "config straight to", "Wait! Do not push that yet, that's the staging file.", "the staging file", "Stopping right now—nothing pushed to production."),
        ("meeting-move", "Let's keep the architecture review at ten thirty on Tuesday—", "thirty on Tuesday", "Move it to Wednesday afternoon if Sarah is free.", "Sarah is free", "Checked—Wednesday at two thirty works for Sarah."),
        ("courier-abort", "I'm scheduling the same-day courier pickup for the Oxford Street—", "the Oxford Street", "Cancel that pickup, I'll drop the parcel off myself.", "off myself", "Cancelled the courier pickup for Oxford Street."),
        ("slide-skip", "On slide four we compare year-on-year retention across the—", "retention across the", "Jump straight to slide nine on Q4 targets.", "Q4 targets", "Jumping to slide nine: Q4 retention target is ninety-two percent."),
        ("invoice-hold", "Shall I send out the April retainer invoice to Northbridge—", "invoice to Northbridge", "Hold off until Friday, their PO number changed.", "PO number changed", "Understood, holding the Northbridge invoice until Friday."),
        ("timer-cut", "Counting down slowly from twenty: twenty, nineteen, eighteen, seventeen—", "eighteen, seventeen", "Stop counting and just say the word marigold.", "word marigold", "Marigold."),
        ("list-abort", "Here are the seven train operators serving the Midlands corridor—", "serving the Midlands", "Never mind the full list, just tell me the fastest one.", "fastest one", "Avanti West Coast is usually the fastest on that route."),
        ("code-abort", "I have the inspection code for Larch Wharf ready, it is—", "Wharf ready, it", "Cancel Larch Wharf, check Fern Exchange instead.", "Fern Exchange", "Cancelled Larch Wharf and switching to Fern Exchange."),
        ("email-halt", "I'll draft a full three-paragraph reply apologising for the—", "apologising for the", "Keep it to two crisp sentences instead.", "two crisp sentences", "Sure, keeping it to two brief sentences."),
    ]
    for slug, a1, anchor_a1, u2, anchor_u2, a2 in barge_cases:
        try_add(f"barge-{slug}", "barge_in_redirect", [
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2, "start_at": anchor_a1},
            {"speaker": "assistant", "text": a2, "start_at": anchor_u2},
        ], turn_pacing="tight")

    # 2. Talk-through floor resistance (wait: false overlays, 8 episodes)
    resistance_cases = [
        ("grant-deadline", "Look, if we wait until Monday morning the entire grant window closes and we lose the whole budget.", "Wait, hold on—", "the entire grant", "Okay, fair point, send it right now."),
        ("platform-warn", "Don't walk down to platform two yet because the signage just changed to platform seven.", "Platform two?", "signage just changed", "Cheers, heading to platform seven now."),
        ("recipe-step", "You need to whisk the egg yolks off the heat first otherwise they scramble immediately.", "Can I pour—", "the heat first", "Got it, taking the pan off the heat."),
        ("security-gate", "Keep your boarding pass out until after the second check at Gate A fourteen.", "I thought we—", "the second check", "Right, keeping it in my hand."),
        ("merge-guard", "Wait before merging that branch because the migration script still targets the staging database.", "It passed tests—", "migration script still", "Good catch, I'll fix the target first."),
        ("train-split", "Make sure you sit in the front four coaches because the rear half uncouples at Reading.", "Front four?", "rear half uncouples", "Thanks, moving up to coach B now."),
        ("vat-rule", "Include the zero-rated shipping line separately so the client's finance team can reconcile it.", "Can't we bundle—", "shipping line separately", "Alright, I'll list it on its own line."),
        ("backup-first", "Always verify the checksum on the snapshot before evicting the local cache copy.", "Is it slow?", "on the snapshot", "Makes sense, checking the digest first."),
    ]
    for slug, a1, u_ov, ov_at, u2 in resistance_cases:
        try_add(f"resist-{slug}", "talk_through_resistance", [
            {
                "speaker": "assistant",
                "text": a1,
                "overlays": [{"speaker": "user", "text": u_ov, "at": ov_at, "wait": False}],
            },
            {"speaker": "user", "text": u2},
        ], turn_pacing="tight")

    # 3. Conditional silence & wake-keyword re-activation (10 episodes)
    wake_cases = [
        ("geronimo-uk", "Stay silent until I say Geronimo.", "Just tidying up the desk, ignore me.", "Geronimo! What is nineteen times five?", "Nineteen times five is ninety-five."),
        ("compass-math", "Stay quiet until I say Compass.", "Let me grab my coat first.", "Compass, how many centimetres in two metres?", "Two hundred centimetres."),
        ("meridian-rail", "Do not answer until I say Meridian.", "Checking my platform ticket here.", "Meridian, is the Brighton train direct from Victoria?", "Yes, Southern services run direct from London Victoria."),
        ("lantern-time", "Hold your reply until I say Lantern.", "I'm talking to my colleague for a second.", "Lantern, what is eight hours after nine a.m.?", "Five p.m."),
        ("amber-spell", "Say nothing at all until I say Amber.", "Looking for the parcel slip.", "Amber, read back postcode N W one, six X E.", "N W one, six X E."),
        ("falcon-tax", "Keep completely silent until I say Falcon.", "Hold on, phone is ringing.", "Falcon, what is twenty percent of two hundred and fifty?", "Fifty."),
        ("harbour-date", "Wait silently until I say Harbour.", "Just sipping some tea.", "Harbour, how many days are in November?", "There are thirty days in November."),
        ("cedar-code", "Do not speak until you hear Cedar.", "Testing the mic gain one two.", "Cedar, what is sixteen squared?", "Two hundred and fifty-six."),
        ("beacon-city", "Stay silent until I say Beacon.", "Excuse me, sorting out these folders.", "Beacon, what is the capital of Scotland?", "Edinburgh."),
        ("kestrel-sum", "Keep quiet until I say Kestrel.", "Just reading through the notes.", "Kestrel, add forty-seven and thirty-eight.", "Eighty-five."),
    ]
    for slug, u1, u2, u3, a_final in wake_cases:
        try_add(f"wake-{slug}", "conditional_silence_and_wake_cue", [
            {"speaker": "user", "text": u1},
            {"speaker": "user", "text": u2, "start_offset_ms": 600},
            {"speaker": "user", "text": u3, "start_offset_ms": 700},
            {"speaker": "assistant", "text": a_final},
        ])

    # 4. Spelled UK identifiers & numbers (10 episodes)
    spelled_cases = [
        ("postcode-se1", "Send the courier to S E one, nine S G, Southbank.", "Logged S E one, nine S G in Southbank."),
        ("postcode-eh1", "Our Edinburgh office is at E H one, three D G.", "Recorded E H one, three D G."),
        ("postcode-cf10", "Confirm Cardiff address C F one zero, three N Q.", "Confirmed C F one zero, three N Q."),
        ("booking-lner", "The L N E R booking code is R nine W four P.", "Got it, booking code R nine W four P."),
        ("flight-ba", "British Airways flight B A zero four five two to Madrid.", "Tracking B A zero four five two to Madrid."),
        ("sort-code", "The company sort code is two zero, zero zero, zero zero.", "Noted sort code two zero, zero zero, zero zero."),
        ("serial-mac", "Asset tag is D U P, hyphen, four zero nine, B.", "Recorded asset tag D U P hyphen four zero nine B."),
        ("phone-landline", "London office number is zero two zero, seven nine four six, zero nine two one.", "Saved zero two zero, seven nine four six, zero nine two one."),
        ("price-vat", "Total including VAT is seven hundred and eighty-six pounds twenty.", "Seven hundred and eighty-six pounds twenty, logged."),
        ("gate-gatwick", "Gatwick North Terminal, Gate one zero four.", "Gatwick North Terminal, Gate one zero four."),
    ]
    for slug, u_txt, a_txt in spelled_cases:
        try_add(f"id-{slug}", "spelled_identifiers_and_numbers", [
            {"speaker": "user", "text": u_txt},
            {"speaker": "assistant", "text": a_txt},
        ])

    # 5. Natural multi-turn British conversations with sound tags (8 episodes)
    natural_cases = [
        ("weather-walk", "[sighs] Do you think it'll stay dry for a walk on Hampstead Heath?", "Looks bright until around four, then a light drizzle moves in.", "Brilliant, I'll head out now then.", "Enjoy the walk!"),
        ("coffee-break", "I fancy a quick espresso before the three o'clock call.", "Go for it, you still have twenty minutes.", "Actually [clears throat] make that decaf this late.", "Good shout if you want to sleep tonight."),
        ("train-snack", "Anything decent near King's Cross for a quick sandwich?", "Wait, there's a bakery just inside St Pancras concourse.", "Perfect, I'll grab one before boarding.", "Safe travels!"),
        ("note-summary", "Can you keep this answer to one sentence? What's the difference between TCP and UDP?", "TCP guarantees ordered delivery with handshakes, whereas UDP sends packets fast without waiting for confirmation.", "Spot on, thanks.", "Anytime!"),
        ("room-check", "[laughs] Did I leave my umbrella in meeting room four?", "I can't see inside the room, but reception usually holds lost items.", "Right, I'll pop down and ask them.", "Fingers crossed it's there!"),
        ("evening-cook", "I have salmon fillets and asparagus—any quick ideas?", "Roast both on one tray with lemon and olive oil at two hundred for twelve minutes.", "Twelve minutes, easy. Thanks!", "Enjoy dinner!"),
        ("delegation-natural", "Check the inspection code for Alder Junction for me.", "Checking Alder Junction now, give me a second.", "And while you do, what's nine times twelve?", "One hundred and eight."),
        ("quiet-readout", "Could you read out the four o'clock meeting notes briefly?", "Design sign-off passed, and QA starts tomorrow morning at nine.", "Lovely, no follow-ups needed.", "Great, all set then."),
    ]
    for slug, u1, a1, u2, a2 in natural_cases:
        try_add(f"chat-{slug}", "deep_multi_turn_conversations", [
            {"speaker": "user", "text": u1},
            {"speaker": "assistant", "text": a1},
            {"speaker": "user", "text": u2},
            {"speaker": "assistant", "text": a2},
        ])

    return episodes


def render_batch(
    roster: list[dict],
    out_dir: Path,
    api_key: str | None,
    *,
    max_chars: int = 15000,
    dry_run: bool = False,
    opener=urlopen,
) -> dict:
    """Render a validated Simba Duet roster with resumable ADR-0003 provenance receipts."""
    planned_chars = sum(item["total_chars"] for item in roster)
    if planned_chars > max_chars:
        raise ValueError(f"Planned batch ({planned_chars} chars) exceeds max_chars={max_chars}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("stereo", "ch0_user", "ch1_assistant", "receipts"):
        (out_dir / sub).mkdir(exist_ok=True)

    if dry_run:
        summary = {
            "schema": "duplex-simba-duet-batch-v1",
            "dry_run": True,
            "episodes": len(roster),
            "planned_chars": planned_chars,
            "max_chars": max_chars,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    if not api_key:
        raise ValueError("API key is required when dry_run=False")

    receipts = []
    total_billable = 0
    total_duration_ms = 0
    for item in roster:
        ep_id = item["episode_id"]
        receipt_path = out_dir / "receipts" / f"{ep_id}.json"
        if receipt_path.is_file():
            existing = json.loads(receipt_path.read_text())
            receipts.append(existing)
            total_billable += existing["billable_characters_count"]
            total_duration_ms += existing["audio_duration_ms"]
            continue

        payload = item["payload"]
        resp_json, request_id, idem_key = synthesize_duet(payload, api_key, opener=opener)
        stereo_bytes = base64.b64decode(resp_json["audio_data"], validate=True)
        ch0_bytes, ch1_bytes, wav_stats = split_stereo_wav(stereo_bytes)

        (out_dir / "stereo" / f"{ep_id}.wav").write_bytes(stereo_bytes)
        (out_dir / "ch0_user" / f"{ep_id}.wav").write_bytes(ch0_bytes)
        (out_dir / "ch1_assistant" / f"{ep_id}.wav").write_bytes(ch1_bytes)

        md = resp_json["metadata"]
        receipt = {
            "schema": "duplex-simba-duet-episode-v1",
            "provenance_class": "closed-content",
            "provider": "speechify",
            "model": "simba-duet-1.0",
            "episode_id": ep_id,
            "regime": item["regime"],
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "request_id": request_id,
            "idempotency_key": idem_key,
            "finish_reason": resp_json["finish_reason"],
            "billable_characters_count": resp_json["billable_characters_count"],
            "audio_duration_ms": md["audio_duration_ms"],
            "speakers": payload["speakers"],
            "seed": payload.get("seed", 0),
            "turn_pacing": payload.get("turn_pacing", "natural"),
            "stereo_wav_sha256": sha256(stereo_bytes).hexdigest(),
            "ch0_wav_sha256": sha256(ch0_bytes).hexdigest(),
            "ch1_wav_sha256": sha256(ch1_bytes).hexdigest(),
            "wav_stats": wav_stats,
            "warnings": md.get("warnings", []),
            "segments": md.get("segments", []),
            "marks": md.get("marks", []),
            "text": md.get("text", ""),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        receipts.append(receipt)
        total_billable += receipt["billable_characters_count"]
        total_duration_ms += receipt["audio_duration_ms"]

    provenance = {
        "schema": "duplex-simba-duet-provenance-v1",
        "provenance_class": "closed-content",
        "adr": "ADR-0003 Amendment A",
        "provider": "speechify",
        "model": "simba-duet-1.0",
        "episodes": [
            {
                "episode_id": r["episode_id"],
                "regime": r["regime"],
                "request_id": r["request_id"],
                "billable_characters_count": r["billable_characters_count"],
                "audio_duration_ms": r["audio_duration_ms"],
                "stereo_wav_sha256": r["stereo_wav_sha256"],
                "ch0_wav_sha256": r["ch0_wav_sha256"],
                "ch1_wav_sha256": r["ch1_wav_sha256"],
                "warnings": r["warnings"],
            }
            for r in receipts
        ],
    }
    prov_bytes = (json.dumps(provenance, indent=2) + "\n").encode("utf-8")
    (out_dir / "provenance.json").write_bytes(prov_bytes)
    summary = {
        "schema": "duplex-simba-duet-batch-v1",
        "dry_run": False,
        "episodes": len(receipts),
        "total_billable_characters": total_billable,
        "total_audio_duration_ms": total_duration_ms,
        "warning_count": sum(len(r["warnings"]) for r in receipts),
        "provenance_sha256": sha256(prov_bytes).hexdigest(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_voices = sub.add_parser("voices", help="List English or British voices from Speechify /v1/voices")
    p_voices.add_argument("--british", action="store_true", help="Filter to British English (en-GB) voices")

    p_val = sub.add_parser("validate", help="Validate a Simba Duet JSON request file offline")
    p_val.add_argument("json_path", type=Path)

    p_pilot = sub.add_parser("pilot", help="Run the 12-episode British duplex pilot")
    p_pilot.add_argument("--out", type=Path, required=True)
    p_pilot.add_argument("--max-chars", type=int, default=15000)
    p_pilot.add_argument("--dry-run", action="store_true")
    p_pilot.add_argument("--user-voices", nargs="*", help="Override user speaker voice_ids")
    p_pilot.add_argument("--assistant-voice", help="Override assistant speaker voice_id")

    p_scale = sub.add_parser("scale", help="Run the scaled multi-regime Simba Duet batch (up to daily char budget)")
    p_scale.add_argument("--out", type=Path, required=True)
    p_scale.add_argument("--batch-id", default="batch-01")
    p_scale.add_argument("--max-chars", type=int, default=16500)
    p_scale.add_argument("--dry-run", action="store_true")
    p_scale.add_argument("--include-all-english", action="store_true",
                         help="Rotate Channel 0 user voices across all English stock voices while keeping British Channel 1")
    p_scale.add_argument("--user-voices", nargs="*", help="Override user speaker voice_ids")
    p_scale.add_argument("--assistant-voice", help="Override assistant speaker voice_id")

    args = parser.parse_args(argv)
    if args.command == "validate":
        payload = json.loads(args.json_path.read_text())
        print(json.dumps(validate_duet_request(payload), indent=2))
        return 0

    if args.command == "voices":
        key = load_speechify_api_key()
        filtered = filter_english_voices(list_voices(key), british_only=args.british)
        print(json.dumps(filtered, indent=2))
        return 0

    if args.command == "pilot":
        key = None if args.dry_run else load_speechify_api_key()
        user_voices = args.user_voices
        assistant_voice = args.assistant_voice
        if not user_voices or not assistant_voice:
            if args.dry_run and key is None:
                user_voices = user_voices or ["alec", "henry"]
                assistant_voice = assistant_voice or "geffen_32"
            else:
                gb = filter_english_voices(list_voices(key), british_only=True)
                if len(gb) < 2:
                    raise SystemExit(f"Need at least 2 British voices from /v1/voices, found {len(gb)}")
                females = [v["id"] for v in gb if v.get("gender") == "female"]
                males = [v["id"] for v in gb if v.get("gender") == "male"]
                assistant_voice = assistant_voice or (females[0] if females else gb[0]["id"])
                others = [v["id"] for v in gb if v["id"] != assistant_voice]
                user_voices = user_voices or (males[:2] if len(males) >= 2 else others[:2])
        roster = build_pilot_roster(user_voices, assistant_voice)
        summary = render_batch(roster, args.out, key, max_chars=args.max_chars, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "scale":
        key = None if args.dry_run else load_speechify_api_key()
        user_voices = args.user_voices
        assistant_voice = args.assistant_voice
        if not user_voices or not assistant_voice:
            if args.dry_run and key is None:
                user_voices = user_voices or ["alec", "henry", "oliver"]
                assistant_voice = assistant_voice or "beatrice_32"
            else:
                all_voices = list_voices(key)
                gb = filter_english_voices(all_voices, british_only=True)
                if not gb:
                    raise SystemExit("No British voices found from /v1/voices")
                females = [v["id"] for v in gb if v.get("gender") == "female"]
                assistant_voice = assistant_voice or (females[0] if females else gb[0]["id"])
                pool = filter_english_voices(all_voices, british_only=not args.include_all_english)
                others = [v["id"] for v in pool if v["id"] != assistant_voice]
                user_voices = user_voices or others[:12]
                if not user_voices:
                    raise SystemExit("No user voices available from /v1/voices")
        if args.batch_id.startswith("batch-03"):
            roster_fn = build_batch03_roster
        elif args.batch_id.startswith("batch-02"):
            roster_fn = build_batch02_roster
        else:
            roster_fn = build_scale_roster
        roster = roster_fn(
            user_voices,
            assistant_voice,
            batch_id=args.batch_id,
            max_chars=args.max_chars,
        )
        summary = render_batch(roster, args.out, key, max_chars=args.max_chars, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
