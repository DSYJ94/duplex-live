"""Compile sealed Simba Duet episodes into Track A prosody SFT and Track B audio-native datasets."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import wave

import numpy as np

from duplex_v2.foreground_contract import BACKCHANNEL, MAX_HOLD_MS, PROBE_PAUSE_MS, WAIT, turn_request
from duplex_v2.prosody import ProsodyTracker

SAMPLE_RATE_HZ = 24_000
FRAME_SAMPLES = 1_920  # 80 ms at 24 kHz


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_segment_text(text: str, seg: dict) -> str:
    """Slice segment text from full episode text using character offsets."""
    start = int(seg.get("start", 0))
    end = int(seg.get("end", start))
    return text[start:end].strip()


def load_mono_pcm16(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a mono 16-bit PCM WAV file as float32 in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as reader:
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        frames = reader.readframes(reader.getnframes())
    if channels != 1 or sample_width != 2:
        raise ValueError(f"Expected mono PCM16 WAV at {wav_path}, got channels={channels}, width={sample_width}")
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return pcm, sample_rate


def causal_prosody_for_window(
    pcm_f32: np.ndarray,
    start_ms: int,
    end_ms: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> tuple[str, dict]:
    """Run causal 80 ms ProsodyTracker frames over [start_ms, end_ms] and return (tag, summary)."""
    start_idx = max(0, int(round(start_ms * sample_rate_hz / 1000.0)))
    end_idx = min(len(pcm_f32), max(start_idx + FRAME_SAMPLES, int(round(end_ms * sample_rate_hz / 1000.0))))
    window = pcm_f32[start_idx:end_idx]
    if len(window) > sample_rate_hz * 3:
        window = window[-(sample_rate_hz * 3):]
    tracker = ProsodyTracker()
    for offset in range(0, len(window), FRAME_SAMPLES):
        chunk = window[offset : offset + FRAME_SAMPLES]
        if len(chunk) < FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: len(chunk)] = chunk
            chunk = padded
        tracker.observe(chunk)
    return tracker.format_tag(), asdict(tracker.summary)


def _is_hesitation_turn(text: str, duration_ms: int) -> bool:
    lower = text.lower()
    return duration_ms >= 1_600 or "..." in text or any(tok in lower for tok in (" um", " uh", "wait a moment"))


def compile_episode_examples(
    receipt: dict,
    pilot_dir: Path,
    *,
    echo_gain_range: tuple[float, float] = (0.04, 0.22),
    echo_delay_ms_range: tuple[int, int] = (18, 65),
) -> tuple[list[dict], list[dict]]:
    """Compile one verified closed-content Simba Duet receipt into Track A and Track B records."""
    if receipt.get("provenance_class") != "closed-content":
        raise ValueError(
            f"Episode {receipt.get('episode_id')} has provenance_class={receipt.get('provenance_class')!r}; "
            "only sealed 'closed-content' episodes may enter Phase 2 training."
        )
    episode_id = str(receipt["episode_id"])
    regime = str(receipt.get("regime", "general"))
    full_text = str(receipt.get("text") or "")
    segments = list(receipt.get("segments") or [])

    ch0_path = pilot_dir / "ch0_user" / f"{episode_id}.wav"
    ch1_path = pilot_dir / "ch1_assistant" / f"{episode_id}.wav"
    if not ch0_path.exists() or not ch1_path.exists():
        raise FileNotFoundError(f"Missing stereo split WAVs for {episode_id}: {ch0_path}, {ch1_path}")

    ch0_pcm, sample_rate = load_mono_pcm16(ch0_path)
    if sample_rate != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz audio for {episode_id}, got {sample_rate}")

    rng = random.Random(hashlib.sha256(episode_id.encode("utf-8")).hexdigest())
    track_a_records: list[dict] = []
    track_b_records: list[dict] = []
    history: list[dict[str, str]] = []

    idx = 0
    while idx < len(segments):
        seg = segments[idx]
        speaker = seg.get("speaker")
        seg_text = extract_segment_text(full_text, seg)
        if not seg_text:
            idx += 1
            continue

        if speaker != "user":
            history.append({"role": "assistant", "content": seg_text})
            idx += 1
            continue

        u_start = int(seg.get("start_time") or 0)
        u_end = int(seg.get("end_time") or (u_start + 800))
        u_dur = max(0, u_end - u_start)
        prosody_tag, prosody_summary = causal_prosody_for_window(ch0_pcm, u_start, u_end, sample_rate)

        # Optional mid-turn <|wait|> supervision for long or hesitating user turns.
        if _is_hesitation_turn(seg_text, u_dur) and len(seg_text.split()) >= 5:
            words = seg_text.split()
            prefix = " ".join(words[: max(3, len(words) // 2)])
            mid_end = u_start + max(400, int(u_dur * 0.55))
            mid_tag, mid_summary = causal_prosody_for_window(ch0_pcm, u_start, mid_end, sample_rate)
            wait_req = turn_request(
                prefix,
                pause_ms=320,
                history=tuple(dict(h) for h in history),
                state="idle",
                prosody=mid_tag,
                natural_persona=True,
            )
            track_a_records.append({
                "schema": "duplex-track-a-prosody-sft-v1",
                "episode_id": episode_id,
                "regime": regime,
                "example_type": "mid_turn_wait",
                "provenance_class": "closed-content",
                "text": prefix,
                "pause_ms": 320,
                "history": [dict(h) for h in history],
                "state": "idle",
                "pending": None,
                "prosody_tag": mid_tag,
                "natural_persona": True,
                "messages": wait_req["messages"],
                "target": WAIT,
                "prosody_summary": mid_summary,
            })

        next_seg = segments[idx + 1] if idx + 1 < len(segments) else None
        if next_seg is not None and next_seg.get("speaker") == "assistant":
            a_text = extract_segment_text(full_text, next_seg)
            a_start = int(next_seg.get("start_time") or (u_end + 240))
            a_end = int(next_seg.get("end_time") or (a_start + 800))
            is_overlay = bool(next_seg.get("overlay")) or (regime == "backchannel" and len(a_text.split()) <= 5)
            raw_pause = max(PROBE_PAUSE_MS, a_start - u_end) if a_start >= u_end else PROBE_PAUSE_MS
            pause_ms = min(MAX_HOLD_MS, max(PROBE_PAUSE_MS, ((raw_pause + 40) // 80) * 80))
            target_text = f"{BACKCHANNEL} {a_text}".strip() if is_overlay else a_text
            example_type = "backchannel" if is_overlay else ("barge_in_redirect" if regime == "barge_in_redirect" else "turn_response")

            req = turn_request(
                seg_text,
                pause_ms=pause_ms,
                history=tuple(dict(h) for h in history),
                state="idle",
                prosody=prosody_tag,
                natural_persona=True,
            )
            track_a_records.append({
                "schema": "duplex-track-a-prosody-sft-v1",
                "episode_id": episode_id,
                "regime": regime,
                "example_type": example_type,
                "provenance_class": "closed-content",
                "text": seg_text,
                "pause_ms": pause_ms,
                "history": [dict(h) for h in history],
                "state": "idle",
                "pending": None,
                "prosody_tag": prosody_tag,
                "natural_persona": True,
                "messages": req["messages"],
                "target": target_text,
                "prosody_summary": prosody_summary,
            })

            track_b_records.append({
                "schema": "duplex-track-b-audio-native-v1",
                "episode_id": episode_id,
                "regime": regime,
                "turn_index": int(seg.get("turn_index", idx)),
                "provenance_class": "closed-content",
                "sample_rate_hz": sample_rate,
                "ch0_user_wav": str(ch0_path),
                "ch1_assistant_wav": str(ch1_path),
                "user_start_ms": u_start,
                "user_end_ms": u_end,
                "assistant_start_ms": a_start,
                "assistant_end_ms": a_end,
                "overlay": is_overlay,
                "echo_mix": {
                    "enabled": True,
                    "gain": round(rng.uniform(*echo_gain_range), 4),
                    "delay_ms": rng.randint(*echo_delay_ms_range),
                },
                "thinker_messages": req["messages"],
                "thinker_target": target_text,
                "talker_target": {
                    "text": a_text,
                    "wav": str(ch1_path),
                    "start_ms": a_start,
                    "end_ms": a_end,
                    "path": "path2_neural_codec",
                },
            })

            history.append({"role": "user", "content": seg_text})
            history.append({"role": "assistant", "content": a_text})
            idx += 2
            continue

        if next_seg is None or next_seg.get("speaker") == "user":
            if regime == "conditional_silence_and_wake_cue":
                silent_req = turn_request(
                    seg_text,
                    pause_ms=960,
                    history=tuple(dict(h) for h in history),
                    state="idle",
                    prosody=prosody_tag,
                    natural_persona=True,
                )
                track_a_records.append({
                    "schema": "duplex-track-a-prosody-sft-v1",
                    "episode_id": episode_id,
                    "regime": regime,
                    "example_type": "stay_silent",
                    "provenance_class": "closed-content",
                    "text": seg_text,
                    "pause_ms": 960,
                    "history": [dict(h) for h in history],
                    "state": "idle",
                    "pending": None,
                    "prosody_tag": prosody_tag,
                    "natural_persona": True,
                    "messages": silent_req["messages"],
                    "target": "[stayed silent]",
                    "target_tool_calls": [{
                        "type": "function",
                        "function": {"name": "stay_silent", "arguments": {"reason": "waiting for user wake keyword"}},
                    }],
                    "prosody_summary": prosody_summary,
                })
                history.append({"role": "user", "content": seg_text})
                history.append({"role": "assistant", "content": "[stayed silent]"})
                idx += 1
                continue

        history.append({"role": "user", "content": seg_text})
        idx += 1

    return track_a_records, track_b_records


def compile_phase2_dataset(pilot_dirs: Path | list[Path] | tuple[Path, ...], out_dir: Path) -> dict:
    """Compile sealed Simba Duet receipts from one or more directories into JSONL datasets + manifest."""
    if isinstance(pilot_dirs, (str, Path)):
        dir_list = [Path(pilot_dirs)]
    else:
        dir_list = [Path(p) for p in pilot_dirs]
    if not dir_list:
        raise ValueError("Expected at least one pilot/batch directory")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track_a_path = out_dir / "track_a_prosody_sft.jsonl"
    track_b_path = out_dir / "track_b_audio_native.jsonl"

    all_a: list[dict] = []
    all_b: list[dict] = []
    regime_counts: dict[str, int] = {}
    seen_episodes: set[str] = set()

    for pilot_dir in dir_list:
        receipts_dir = pilot_dir / "receipts"
        receipt_paths = sorted(receipts_dir.glob("*.json"))
        if not receipt_paths:
            raise FileNotFoundError(f"No episode receipts found under {receipts_dir}")
        for path in receipt_paths:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            ep_id = str(receipt.get("episode_id", ""))
            if ep_id in seen_episodes:
                raise ValueError(f"Duplicate episode_id {ep_id!r} across Phase 2 input batches")
            seen_episodes.add(ep_id)
            a_recs, b_recs = compile_episode_examples(receipt, pilot_dir)
            all_a.extend(a_recs)
            all_b.extend(b_recs)
            regime = str(receipt.get("regime", "general"))
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

    track_a_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_a),
        encoding="utf-8",
    )
    track_b_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_b),
        encoding="utf-8",
    )

    manifest = {
        "schema": "duplex-phase2-dataset-manifest-v1",
        "provenance_class": "closed-content",
        "pilot_dir": str(dir_list[0]),
        "source_dirs": [str(p) for p in dir_list],
        "episode_count": len(seen_episodes),
        "regime_counts": regime_counts,
        "track_a_examples": len(all_a),
        "track_b_examples": len(all_b),
        "track_a_path": str(track_a_path),
        "track_b_path": str(track_b_path),
        "track_a_sha256": _sha256_file(track_a_path),
        "track_b_sha256": _sha256_file(track_b_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def compile_phase2_sft_epoch(
    track_a_jsonl: Path,
    tokenizer,
    out_dir: Path,
    *,
    model_pin: tuple[str, str],
    world_size: int = 1,
    examples_per_microbatch: int = 2,
    microbatches_per_update: int = 2,
    max_padded_tokens_per_microbatch: int | None = 4096,
    mix_replay_archive: Path | None = None,
    phase2_repeat: int = 1,
    max_gate_c_examples: int = 400,
    max_replay_examples: int = 400,
) -> dict:
    """Compile Track A prosody SFT JSONL into an archive + plan verified by sft_train.epoch_inputs."""
    from duplex_v2.foreground_contract import action_token_ids
    from duplex_v2.sft_data import compile_foreground_turn

    rows_in = [
        json.loads(line)
        for line in Path(track_a_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows_in:
        raise ValueError("Cannot compile SFT epoch from empty track_a_prosody_sft.jsonl")
    if phase2_repeat < 1:
        raise ValueError("phase2_repeat must be >= 1")

    out_dir = Path(out_dir)
    archive_dir = out_dir / "archive"
    plan_dir = out_dir / "plan"
    archive_dir.mkdir(parents=True, exist_ok=True)
    plan_dir.mkdir(parents=True, exist_ok=True)

    base_examples: list[dict] = []
    groups: set[str] = set()
    for idx, row in enumerate(rows_in):
        if row.get("provenance_class") != "closed-content":
            raise ValueError(f"Row {idx} is not sealed closed-content")
        if row.get("target_tool_calls"):
            target = {"role": "assistant", "content": "", "tool_calls": row["target_tool_calls"]}
        else:
            target = {"role": "assistant", "content": row["target"]}
        compiled = compile_foreground_turn(
            tokenizer,
            text=row["text"],
            pause_ms=int(row["pause_ms"]),
            target=target,
            history=tuple(dict(h) for h in row.get("history") or ()),
            state=row.get("state", "idle"),
            pending=row.get("pending"),
            prosody=row.get("prosody_tag"),
            natural_persona=bool(row.get("natural_persona", True)),
        )
        ex_id = f"p2-{idx:05d}-{row['episode_id']}"
        group = str(row.get("regime", "general"))
        groups.add(group)
        base_examples.append({
            "id": ex_id,
            "group": group,
            "pool": "curriculum",
            **compiled,
        })

    examples: list[dict] = []
    for rep in range(phase2_repeat):
        for ex in base_examples:
            if phase2_repeat == 1:
                examples.append(ex)
            else:
                examples.append({**ex, "id": f"{ex['id']}-r{rep}"})

    category_loss_weight = {g: 1.0 for g in sorted(groups)}
    if mix_replay_archive is not None:
        mix_dir = Path(mix_replay_archive)
        mix_summary = json.loads((mix_dir / "summary.json").read_text(encoding="utf-8"))
        for g, w in (mix_summary.get("category_loss_weight") or {}).items():
            category_loss_weight.setdefault(g, float(w))
        mix_rows = [
            json.loads(line)
            for line in (mix_dir / "examples.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if max_padded_tokens_per_microbatch is not None:
            mix_rows = [r for r in mix_rows if len(r["input_ids"]) <= max_padded_tokens_per_microbatch]

        def _stride_pick(pool_rows: list[dict], limit: int) -> list[dict]:
            if limit <= 0 or not pool_rows:
                return []
            if len(pool_rows) <= limit:
                return list(pool_rows)
            step = len(pool_rows) / float(limit)
            return [pool_rows[int(i * step)] for i in range(limit)]

        cur_pick = _stride_pick([r for r in mix_rows if r.get("pool") == "curriculum"], max_gate_c_examples)
        rep_pick = _stride_pick([r for r in mix_rows if r.get("pool") == "replay"], max_replay_examples)
        seen_ids = {ex["id"] for ex in examples}
        for r in (*cur_pick, *rep_pick):
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                examples.append(r)
        random.Random(42).shuffle(examples)

    examples_path = archive_dir / "examples.jsonl"
    examples_path.write_text(
        "".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in examples),
        encoding="utf-8",
    )
    foreground_contract = {
        "version": 1,
        "action_tokens": action_token_ids(tokenizer),
    }
    archive_summary = {
        "schema": "duplex-phase2-sft-archive-v1",
        "model": model_pin[0],
        "revision": model_pin[1],
        "examples": len(examples),
        "examples_sha256": _sha256_file(examples_path),
        "category_loss_weight": category_loss_weight,
        "foreground_contract": foreground_contract,
    }
    archive_summary_path = archive_dir / "summary.json"
    archive_summary_path.write_text(json.dumps(archive_summary, indent=2) + "\n", encoding="utf-8")

    admission = {
        "schema": "duplex-v2-training-admission-v1",
        "training_admitted": True,
        "selected_s1": list(model_pin),
        "compiled_receipt_sha256": _sha256_file(archive_summary_path),
        "foreground_contract": foreground_contract,
    }
    (archive_dir / "admission.json").write_text(json.dumps(admission, indent=2) + "\n", encoding="utf-8")

    by_id = {ex["id"]: ex for ex in examples}
    step_capacity = max(1, world_size * microbatches_per_update * examples_per_microbatch)
    updates: list[dict] = []
    for u_idx, start in enumerate(range(0, len(examples), step_capacity), 1):
        chunk = examples[start : start + step_capacity]
        rank_microbatches: list[list[list[str]]] = [
            [[] for _ in range(microbatches_per_update)] for _ in range(world_size)
        ]
        for j, ex in enumerate(chunk):
            r = j % world_size
            m = (j // world_size) % microbatches_per_update
            rank_microbatches[r][m].append(ex["id"])
        if max_padded_tokens_per_microbatch is not None:
            for r in range(world_size):
                for m in range(microbatches_per_update):
                    batch = rank_microbatches[r][m]
                    if batch and len(batch) * max(len(by_id[eid]["input_ids"]) for eid in batch) > max_padded_tokens_per_microbatch:
                        raise ValueError("Compiled microbatch exceeds max_padded_tokens_per_microbatch")
        identifiers = [ex["id"] for ex in chunk]
        loss_mass = math.fsum(
            len(by_id[eid]["assistant_positions"])
            * (category_loss_weight[by_id[eid]["group"]] if by_id[eid]["pool"] == "curriculum" else 1.0)
            for eid in identifiers
        )
        updates.append({
            "update": u_idx,
            "rank_microbatches": rank_microbatches,
            "examples": len(identifiers),
            "loss_weight": loss_mass,
        })

    updates_path = plan_dir / "updates.jsonl"
    updates_path.write_text(
        "".join(json.dumps(upd, ensure_ascii=False) + "\n" for upd in updates),
        encoding="utf-8",
    )
    plan_summary = {
        "schema": "duplex-phase2-sft-plan-v1",
        "compiled_receipt_sha256": _sha256_file(archive_summary_path),
        "world_size": world_size,
        "updates": len(updates),
        "updates_sha256": _sha256_file(updates_path),
        "schedule": {
            "microbatches_per_update": microbatches_per_update,
            "examples_per_microbatch": examples_per_microbatch,
            "max_padded_tokens_per_microbatch": max_padded_tokens_per_microbatch,
        },
    }
    (plan_dir / "summary.json").write_text(json.dumps(plan_summary, indent=2) + "\n", encoding="utf-8")
    return {"archive": archive_summary, "plan": plan_summary, "archive_dir": str(archive_dir), "plan_dir": str(plan_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile sealed Simba Duet episodes into Phase 2 datasets.")
    parser.add_argument("--pilot-dir", action="append", type=Path, required=True,
                        help="Directory with receipts/, ch0_user/, ch1_assistant/ (repeatable).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL datasets and manifest.")
    args = parser.parse_args(argv)
    manifest = compile_phase2_dataset(args.pilot_dir, args.out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
