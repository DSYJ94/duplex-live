"""Track B Stage 1 audio-projector alignment trainer, log-mel extractor, and cluster launchers."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from duplex_v2.audio_native import (
    AudioProjectorNumpy,
    ENCODER_CATALOG,
    ProjectorConfig,
    build_torch_audio_projector,
    projector_binding_receipt,
    verify_freeze_invariants,
)
from duplex_v2.foreground_contract import (
    SYSTEM_TRACK_B_AUDIO_NATIVE, TRACK_B_ACTION_TOKEN_IDS,
    ensure_track_b_action_tokens, track_b_history_reply,
)
from duplex_v2.phase2_dataset import SAMPLE_RATE_HZ, load_mono_pcm16


@dataclass(frozen=True)
class TrackBStage1Config:
    """Configuration for Track B Stage 1 Ultravox-style projector alignment."""

    encoder_id: str = "whisper-large-v3-turbo"
    thinker_id: str = "qwen3.6-35b-a3b"
    downsample_factor: int = 8
    hidden_dim: int = 4096
    projector_act: str = "swiglu"
    learning_rate: float = 1e-4
    batch_size: int = 4
    steps: int = 20
    echo_augmentation: bool = True
    encoder_lora_rank: int = 0
    warmup_steps: int = 10
    grad_clip_norm: float = 1.0
    save_every_steps: int = 50
    seed: int = 42


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mix_room_echo(
    user_pcm: np.ndarray,
    assistant_pcm: np.ndarray,
    *,
    gain: float,
    delay_ms: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    causal_cutoff_ms: int | None = None,
) -> np.ndarray:
    """Mix delayed, attenuated prior assistant playback into the user microphone channel.

    When causal_cutoff_ms is set, all assistant samples at t >= causal_cutoff_ms are
    zeroed before shifting so current/future target answers never leak into the input.
    """
    user = np.asarray(user_pcm, dtype=np.float32)
    assistant = np.asarray(assistant_pcm, dtype=np.float32)
    if gain <= 0.0 or len(assistant) == 0:
        return user.copy()
    if causal_cutoff_ms is not None:
        cutoff_idx = max(0, int(round(causal_cutoff_ms * sample_rate_hz / 1000.0)))
        assistant = assistant[:cutoff_idx]
        if len(assistant) == 0:
            return user.copy()
    delay_samples = max(0, int(round(delay_ms * sample_rate_hz / 1000.0)))
    mixed = user.copy()
    if delay_samples >= len(mixed):
        return mixed
    copy_len = min(len(assistant), len(mixed) - delay_samples)
    mixed[delay_samples : delay_samples + copy_len] += float(gain) * assistant[:copy_len]
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def mix_non_speech_impulses(
    pcm_f32: np.ndarray,
    *,
    seed: int = 0,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    num_impulses: int = 3,
) -> np.ndarray:
    """Inject synthetic low-frequency footsteps (<200 Hz) and short table taps for noise-immune training."""
    signal = np.asarray(pcm_f32, dtype=np.float32).copy()
    if len(signal) < 1200:
        return signal
    rng = np.random.default_rng(seed)
    for idx in range(num_impulses):
        pos = int(rng.integers(0, max(1, len(signal) - 1200)))
        if idx % 2 == 0:
            # Low-frequency footstep thud (45-120 Hz damped sinusoid, 50 ms)
            dur = int(0.05 * sample_rate_hz)
            t = np.arange(dur, dtype=np.float32) / sample_rate_hz
            freq = float(rng.uniform(45.0, 120.0))
            amp = float(rng.uniform(0.08, 0.20))
            pulse = amp * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.015)
        else:
            # Short percussive table tap (12 ms exponential decay)
            dur = int(0.012 * sample_rate_hz)
            t = np.arange(dur, dtype=np.float32) / sample_rate_hz
            amp = float(rng.uniform(0.08, 0.22))
            pulse = amp * rng.normal(0.0, 1.0, size=dur).astype(np.float32) * np.exp(-t / 0.003)
        end = min(len(signal), pos + len(pulse))
        signal[pos:end] += pulse[: end - pos]
    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def extract_log_mel_frames(
    pcm_f32: np.ndarray,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    n_mels: int = 80,
    frame_ms: int = 20,
    hop_ms: int = 10,
) -> np.ndarray:
    """Compute causal log10-mel spectrogram frames [T, n_mels] in float32 using NumPy."""
    signal = np.asarray(pcm_f32, dtype=np.float32)
    frame_len = max(16, int(round(frame_ms * sample_rate_hz / 1000.0)))
    hop_len = max(8, int(round(hop_ms * sample_rate_hz / 1000.0)))
    n_fft = 1 << (frame_len - 1).bit_length()
    if len(signal) < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: len(signal)] = signal
        signal = padded

    n_frames = 1 + (len(signal) - frame_len) // hop_len
    strides = (signal.strides[0] * hop_len, signal.strides[0])
    frames = np.lib.stride_tricks.as_strided(signal, shape=(n_frames, frame_len), strides=strides)
    window = np.hanning(frame_len).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, n=n_fft, axis=-1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)

    mel_points = np.linspace(_hz_to_mel(np.array(0.0)), _hz_to_mel(np.array(sample_rate_hz / 2.0)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate_hz).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)

    mel_spec = np.maximum(power @ fbank.T, 1e-10)
    return np.log10(mel_spec).astype(np.float32)


def validate_stage1_manifest(manifest_path: Path) -> dict:
    """Validate Track B dataset manifest provenance, non-empty split, and SHA-256."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("provenance_class") not in {"open", "closed-content"}:
        raise ValueError(
            f"Track B training requires provenance_class in {{'open', 'closed-content'}}, "
            f"got {manifest.get('provenance_class')!r}"
        )
    track_b_path = Path(manifest["track_b_path"])
    if not track_b_path.exists():
        raise FileNotFoundError(f"Track B dataset missing at {track_b_path}")
    actual_sha = _sha256_file(track_b_path)
    if actual_sha != manifest.get("track_b_sha256"):
        raise ValueError(
            f"Track B SHA-256 mismatch: expected {manifest.get('track_b_sha256')}, got {actual_sha}"
        )
    if int(manifest.get("track_b_examples", 0)) <= 0:
        raise ValueError("Track B dataset must contain at least one training example")
    return manifest


def _synthetic_stage1_named_params() -> list[tuple[str, bool]]:
    """Minimal parameter list representing Stage 1 freeze invariants (only audio_projector.* trainable)."""
    return [
        ("audio_encoder.conv1.weight", False),
        ("model.layers.0.self_attn.q_proj.weight", False),
        ("neural_talker.codec_head.weight", False),
        ("audio_projector.gate_proj.weight", True),
        ("audio_projector.up_proj.weight", True),
        ("audio_projector.down_proj.weight", True),
    ]


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def run_torch_stage1_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    out_dir: Path,
    encoder_fn=None,
    thinker_target_fn=None,
    encoder_path: Path | None = None,
    thinker_path: Path | None = None,
) -> dict:
    """Run PyTorch Stage 1 Ultravox SwiGLU projector alignment with freeze verification."""
    import torch
    import torch.nn.functional as F

    if not records:
        raise ValueError("Expected non-empty Track B records for Stage 1 training")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    binding = projector_binding_receipt(proj_cfg)
    projector = build_torch_audio_projector(proj_cfg)

    named_params = [(f"audio_projector.{name}", param.requires_grad) for name, param in projector.named_parameters()]
    freeze_report = verify_freeze_invariants(
        named_params,
        stage=1,
        allow_encoder_lora=config.encoder_lora_rank > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    projector = projector.to(device)
    projector.train()

    if encoder_fn is None or thinker_target_fn is None:
        if encoder_path is None or thinker_path is None:
            raise ValueError("Provide encoder_fn/thinker_target_fn or --encoder-path/--thinker-path")
        from scipy.signal import resample_poly
        from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

        feat_extractor = WhisperFeatureExtractor.from_pretrained(str(encoder_path), local_files_only=True)
        whisper_encoder = WhisperModel.from_pretrained(str(encoder_path), local_files_only=True).encoder.to(
            device=device, dtype=torch.float32
        ).eval()
        for p in whisper_encoder.parameters():
            p.requires_grad_(False)

        # Verify freeze invariants over real encoder + projector parameters.
        full_named = [
            *[(f"audio_encoder.{n}", p.requires_grad) for n, p in whisper_encoder.named_parameters()],
            *named_params,
        ]
        freeze_report = verify_freeze_invariants(
            full_named,
            stage=1,
            allow_encoder_lora=config.encoder_lora_rank > 0,
        )

        try:
            tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), local_files_only=True, fix_mistral_regex=True)
        except TypeError:
            tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), local_files_only=True)
        index_file = Path(thinker_path) / "model.safetensors.index.json"
        if index_file.exists():
            from safetensors.torch import safe_open

            weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
            embed_key = next(
                (k for k in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight") if k in weight_map),
                next((k for k in weight_map if k.endswith("embed_tokens.weight")), None),
            )
            if not embed_key:
                raise KeyError("No embed_tokens.weight key found in model.safetensors.index.json")
            with safe_open(str(Path(thinker_path) / weight_map[embed_key]), framework="pt", device="cpu") as sf:
                embed_weight = sf.get_tensor(embed_key).to(device=device, dtype=torch.float32)
        else:
            from transformers import AutoModelForCausalLM

            thinker = AutoModelForCausalLM.from_pretrained(
                str(thinker_path), torch_dtype=torch.bfloat16, local_files_only=True
            )
            embed_weight = thinker.get_input_embeddings().weight.detach().to(device=device, dtype=torch.float32)
            del thinker
        embed_weight.requires_grad_(False)

        def encoder_fn(batch_recs: list[dict]):
            waves_16k = []
            frame_counts = []
            k = config.downsample_factor
            for rec in batch_recs:
                ch0, _ = load_mono_pcm16(Path(rec["ch0_user_wav"]))
                ch1, _ = load_mono_pcm16(Path(rec["ch1_assistant_wav"]))
                echo_cfg = rec.get("echo_mix") or {}
                if config.echo_augmentation and echo_cfg.get("enabled"):
                    ch0 = mix_room_echo(ch0, ch1, gain=float(echo_cfg["gain"]), delay_ms=int(echo_cfg["delay_ms"]))
                if "user_start_ms" in rec and "user_end_ms" in rec:
                    s_idx = max(0, int(round(int(rec["user_start_ms"]) * SAMPLE_RATE_HZ / 1000.0)))
                    e_idx = min(len(ch0), max(s_idx + 1920, int(round(int(rec["user_end_ms"]) * SAMPLE_RATE_HZ / 1000.0))))
                    ch0 = ch0[s_idx:e_idx]
                wav_16k = resample_poly(ch0, 2, 3).astype(np.float32)
                waves_16k.append(wav_16k)
                est_frames = max(k, int(math.ceil(len(wav_16k) / 16000.0 * 50.0)))
                est_frames = min(1500, ((est_frames + k - 1) // k) * k)
                frame_counts.append(est_frames)
            inputs = feat_extractor(waves_16k, sampling_rate=16_000, return_tensors="pt")
            input_features = inputs["input_features"].to(device=device, dtype=torch.float32)
            with torch.no_grad():
                enc_out = whisper_encoder(input_features).last_hidden_state
            max_frames = max(frame_counts)
            return enc_out[:, :max_frames, :].float()

        def thinker_target_fn(batch_recs: list[dict], projected_len: int):
            targets = []
            for rec in batch_recs:
                raw_content = ""
                if rec.get("thinker_messages"):
                    raw_content = str(rec["thinker_messages"][-1].get("content", ""))
                    if "\n" in raw_content and raw_content.startswith("[pause_ms="):
                        raw_content = raw_content.split("\n", 1)[1]
                text = raw_content.strip() or rec["talker_target"]["text"]
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    ids = [tokenizer.eos_token_id or 0]
                id_tensor = torch.tensor(ids, dtype=torch.long, device=device)
                with torch.no_grad():
                    emb = F.embedding(id_tensor, embed_weight).float()
                    if emb.shape[0] != projected_len:
                        emb = F.interpolate(
                            emb.T.unsqueeze(0), size=projected_len, mode="linear", align_corners=False
                        ).squeeze(0).T
                targets.append(emb)
            return torch.stack(targets, dim=0)

    optimizer = torch.optim.AdamW(projector.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps),
    )

    loss_history: list[float] = []
    for step in range(config.steps):
        batch = [records[(step * config.batch_size + i) % len(records)] for i in range(config.batch_size)]
        enc_features = encoder_fn(batch).to(device=device, dtype=torch.float32)
        projected = projector(enc_features)
        target_emb = thinker_target_fn(batch, projected.shape[1]).to(device=device, dtype=torch.float32)

        mse_loss = F.mse_loss(projected, target_emb)
        cos_loss = (1.0 - F.cosine_similarity(projected, target_emb, dim=-1)).mean()
        loss = 0.5 * mse_loss + 0.5 * cos_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        loss_history.append(round(float(loss.item()), 6))

    ckpt_path = out_dir / "projector_final.pt"
    torch.save({"state_dict": projector.state_dict(), "projector_binding": binding}, ckpt_path)
    receipt = {
        "schema": "duplex-track-b-stage1-receipt-v1",
        "mode": "torch_stage1",
        "config": asdict(config),
        "projector_binding": binding,
        "freeze_invariants": freeze_report,
        "steps_completed": config.steps,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "loss_history": loss_history,
        "projector_checkpoint": str(ckpt_path),
        "projector_sha256": _sha256_file(ckpt_path),
    }
    (out_dir / "stage1_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _load_frozen_qwen_text_core(thinker_path: Path, device):
    """Load the 40-layer Qwen3.6-35B-A3B text core cleanly with missing_keys assertion & dual EOS."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    is_qwen4 = "qwen4" in str(thinker_path).lower()
    tok_kwargs = {"local_files_only": True, "trust_remote_code": True} if is_qwen4 else {"local_files_only": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), fix_mistral_regex=True, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), **tok_kwargs)
    full_cfg = AutoConfig.from_pretrained(str(thinker_path), **tok_kwargs)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "sdpa"
    if device.type == "cuda" and getattr(text_cfg, "model_type", "") == "qwen3_5_moe_text":
        text_cfg._experts_implementation = "grouped_mm"

    core = AutoModelForCausalLM.from_config(text_cfg, torch_dtype=torch.bfloat16, trust_remote_code=is_qwen4)
    index_file = Path(thinker_path) / "model.safetensors.index.json"
    ignored_non_lm: list[str] = []
    if index_file.exists():
        import gc
        from safetensors.torch import safe_open

        # Move empty initialized skeleton straight to target device so CPU RAM isn't duplicated
        # under unified-memory GH200 Slurm cgroups.
        core = core.to(device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_to_keys: dict[str, list[tuple[str, str]]] = {}
        core_state = core.state_dict()
        for src_key, shard in weight_map.items():
            dst_key = (
                src_key.replace("model.language_model.", "model.", 1)
                if src_key.startswith("model.language_model.")
                else src_key
            )
            if dst_key in core_state:
                shard_to_keys.setdefault(shard, []).append((src_key, dst_key))
            else:
                ignored_non_lm.append(src_key)
        loaded_keys: set[str] = set()
        with torch.no_grad():
            for shard, pairs in shard_to_keys.items():
                with safe_open(str(Path(thinker_path) / shard), framework="pt", device=str(device)) as sf:
                    for src_key, dst_key in pairs:
                        core_state[dst_key].copy_(sf.get_tensor(src_key))
                        loaded_keys.add(dst_key)
        missing_keys = [k for k in core_state.keys() if k not in loaded_keys and not k.endswith(".inv_freq")]
        if missing_keys:
            raise RuntimeError(
                f"Missing LM weights loading {thinker_path}: {missing_keys[:10]} "
                f"({len(missing_keys)} total)"
            )
    else:
        core = AutoModelForCausalLM.from_pretrained(
            str(thinker_path), torch_dtype=torch.bfloat16, local_files_only=True
        )
        core = core.to(device)

    gen_cfg_path = Path(thinker_path) / "generation_config.json"
    eos_ids = [248046, 248044]
    if gen_cfg_path.is_file():
        raw_gen = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        raw_eos = raw_gen.get("eos_token_id")
        if isinstance(raw_eos, list) and raw_eos:
            eos_ids = [int(x) for x in raw_eos]
        elif isinstance(raw_eos, int):
            eos_ids = [raw_eos]
    core.generation_config.eos_token_id = eos_ids

    for p in core.parameters():
        p.requires_grad_(False)
    core.eval()
    meta = {
        "num_hidden_layers": int(getattr(text_cfg, "num_hidden_layers", 40)),
        "eos_token_ids": eos_ids,
        "ignored_non_lm_keys": len(ignored_non_lm),
        "missing_keys": 0,
    }
    return core, tokenizer, meta


def _load_portable_ear(encoder_id: str, encoder_path: Path, device, *, lookahead: int = 0):
    """Load a frozen portable streaming audio encoder (Nemotron FastConformer 12.5 Hz or Whisper Turbo)."""
    import torch

    if encoder_id == "nemotron-fastconformer-0.6b":
        from transformers import AutoModel, AutoProcessor

        try:
            processor = AutoProcessor.from_pretrained(str(encoder_path), local_files_only=True)
        except Exception:
            processor = AutoProcessor.from_pretrained(str(encoder_path), local_files_only=True, trust_remote_code=True)
        if hasattr(processor, "set_num_lookahead_tokens"):
            processor.set_num_lookahead_tokens(lookahead)
        try:
            full_model = AutoModel.from_pretrained(
                str(encoder_path), torch_dtype=torch.float32, local_files_only=True
            )
        except Exception:
            full_model = AutoModel.from_pretrained(
                str(encoder_path), torch_dtype=torch.float32, local_files_only=True, trust_remote_code=True
            )
        encoder = full_model.encoder.to(device=device, dtype=torch.float32).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        def encode_wave_16k(wav_16k: np.ndarray, *, max_frames: int | None = None, downsample_k: int = 1):
            inputs = processor(
                wav_16k,
                sampling_rate=16_000,
                is_streaming=False,
                language="en-GB",
                return_tensors="pt",
            )
            feats = inputs["input_features"].to(device=device, dtype=torch.float32)
            feat_lens = inputs.get("attention_mask")
            enc_kwargs = {"attention_mask": feat_lens.to(device=device) if feat_lens is not None else None}
            import inspect

            if "num_lookahead_tokens" in inspect.signature(encoder.forward).parameters:
                enc_kwargs["num_lookahead_tokens"] = lookahead
            with torch.no_grad():
                out = encoder(feats, **enc_kwargs)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if max_frames is not None:
                hidden = hidden[:, :max_frames, :]
            t = hidden.shape[1]
            usable = max(downsample_k, (t // downsample_k) * downsample_k)
            if usable <= t:
                hidden = hidden[:, :usable, :]
            else:
                pad = torch.zeros((hidden.shape[0], downsample_k - t, hidden.shape[2]), device=device, dtype=hidden.dtype)
                hidden = torch.cat([hidden, pad], dim=1)
            return hidden.float()

        return encoder, encode_wave_16k

    from transformers import WhisperFeatureExtractor, WhisperModel

    feat_extractor = WhisperFeatureExtractor.from_pretrained(str(encoder_path), local_files_only=True)
    encoder = WhisperModel.from_pretrained(str(encoder_path), local_files_only=True).encoder.to(
        device=device, dtype=torch.float32
    ).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    def encode_wave_16k(wav_16k: np.ndarray, *, max_frames: int | None = None, downsample_k: int = 8):
        est_frames = max(downsample_k, int(math.ceil(len(wav_16k) / 16000.0 * 50.0)))
        cap = min(1500, ((est_frames + downsample_k - 1) // downsample_k) * downsample_k)
        if max_frames is not None:
            cap = min(cap, max_frames)
        inputs = feat_extractor([wav_16k], sampling_rate=16_000, return_tensors="pt")
        feats = inputs["input_features"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            hidden = encoder(feats).last_hidden_state[:, :cap, :].float()
        return hidden

    return encoder, encode_wave_16k


def _causal_crop_and_resample(rec: dict, *, echo_augmentation: bool, impulse_seed: int | None = None) -> np.ndarray:
    """Load user audio with strictly causal prior-only echo mixing and optional non-speech impulses."""
    from scipy.signal import resample_poly

    if "audio_wav" in rec and "ch0_user_wav" not in rec:
        # Open-speech single-channel record (LibriSpeech FLAC / Common Voice / WAV).
        audio_path = Path(rec["audio_wav"])
        if audio_path.suffix.lower() == ".wav":
            wav, sr = load_mono_pcm16(audio_path)
        else:
            import soundfile as sf

            raw_wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            wav = raw_wav.mean(axis=1) if raw_wav.ndim == 2 else raw_wav
            wav = np.asarray(wav, dtype=np.float32)
        if sr == 16_000:
            return wav.astype(np.float32)
        if sr == 24_000:
            return resample_poly(wav, 2, 3).astype(np.float32)
        return resample_poly(wav, 16_000, sr).astype(np.float32)

    ch0, sr0 = load_mono_pcm16(Path(rec["ch0_user_wav"]))
    ch1_path = rec.get("ch1_assistant_wav")
    echo_cfg = rec.get("echo_mix") or {}
    if echo_augmentation and echo_cfg.get("enabled") and ch1_path:
        ch1, _ = load_mono_pcm16(Path(ch1_path))
        delay_ms = int(echo_cfg.get("delay_ms", 25))
        u_end = int(rec.get("user_end_ms", 0) or 0)
        a_start = int(rec.get("assistant_start_ms", u_end) or u_end)
        # Strict causality: exclude current/future target assistant answer from echo.
        causal_cutoff_ms = max(0, min(a_start, max(0, u_end - delay_ms))) if u_end > 0 else 0
        ch0 = mix_room_echo(
            ch0,
            ch1,
            gain=float(echo_cfg["gain"]),
            delay_ms=delay_ms,
            sample_rate_hz=sr0,
            causal_cutoff_ms=causal_cutoff_ms,
        )
    if impulse_seed is not None:
        ch0 = mix_non_speech_impulses(ch0, seed=impulse_seed, sample_rate_hz=sr0, num_impulses=2)
    if "user_start_ms" in rec and "user_end_ms" in rec:
        s_idx = max(0, int(round(int(rec["user_start_ms"]) * sr0 / 1000.0)))
        e_idx = min(len(ch0), max(s_idx + 1920, int(round(int(rec["user_end_ms"]) * sr0 / 1000.0))))
        ch0 = ch0[s_idx:e_idx]
    crop_ratio = rec.get("crop_ratio")
    if crop_ratio is not None:
        ratio = max(0.15, min(1.0, float(crop_ratio)))
        cut = max(int(round(0.32 * sr0)), int(round(len(ch0) * ratio)))
        ch0 = ch0[: min(len(ch0), cut)]
    if sr0 == 16_000:
        return ch0.astype(np.float32)
    return resample_poly(ch0, 2, 3).astype(np.float32)


def _record_user_transcript(rec: dict) -> str:
    if rec.get("transcript"):
        return str(rec["transcript"]).strip()
    if rec.get("thinker_messages"):
        raw = str(rec["thinker_messages"][-1].get("content", ""))
        if "\n" in raw and raw.startswith("[pause_ms="):
            raw = raw.split("\n", 1)[1]
        if raw.strip():
            return raw.strip()
    return str((rec.get("talker_target") or {}).get("text", "")).strip()


def _apply_chat_prefix_suffix(tokenizer, system_text: str, history: list | tuple = ()):
    messages = [{"role": "system", "content": system_text}]
    for item in history or ():
        if isinstance(item, dict) and item.get("role") and item.get("content") is not None:
            messages.append({"role": str(item["role"]), "content": str(item["content"])})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            messages.append({"role": str(item[0]), "content": str(item[1])})
    messages.append({"role": "user", "content": "__AUDIO__"})
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        template_str = tokenizer.apply_chat_template(
            messages,
            enable_thinking=False,
            **kwargs,
        )
    except TypeError:
        template_str = tokenizer.apply_chat_template(
            messages,
            **kwargs,
        )
    return template_str.split("__AUDIO__", 1)


def build_hidden_state_talker_bridge(d_thinker: int = 2048, bottleneck_dim: int = 256, d_talker: int = 2048):
    """Build portable Stage 3 Thinker-to-Talker prosody bottleneck bridge (~1M params, Qwen3-TTS 2048-d default)."""
    import torch.nn as nn

    class HiddenStateTalkerBridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_norm = nn.LayerNorm(d_thinker)
            self.down = nn.Linear(d_thinker, bottleneck_dim, bias=False)
            self.act = nn.SiLU()
            self.up = nn.Linear(bottleneck_dim, d_talker, bias=False)
            self.out_norm = nn.LayerNorm(d_talker)

        def forward(self, hidden_states, speaker_embed=None):
            z = self.up(self.act(self.down(self.in_norm(hidden_states))))
            if speaker_embed is not None:
                z = z + speaker_embed
            return self.out_norm(z)

    return HiddenStateTalkerBridge()


def run_stage1_projector_training(
    config: TrackBStage1Config,
    *,
    out_dir: Path,
    manifest_path: Path | None = None,
    dry_run_synthetic: bool = False,
    encoder_path: Path | None = None,
    thinker_path: Path | None = None,
) -> dict:
    """Run Track B Stage 1 projector alignment (or CPU-only synthetic dry run)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    binding = projector_binding_receipt(proj_cfg)
    freeze_report = verify_freeze_invariants(
        _synthetic_stage1_named_params(),
        stage=1,
        allow_encoder_lora=config.encoder_lora_rank > 0,
    )

    if dry_run_synthetic:
        rng = np.random.default_rng(config.seed)
        projector = AudioProjectorNumpy(proj_cfg, seed=config.seed)
        encoder_dim = ENCODER_CATALOG[config.encoder_id].d_audio
        enc_frames = rng.normal(0.0, 0.25, size=(1, 16, encoder_dim)).astype(np.float32)
        projected = projector.forward(enc_frames)
        user_sig = rng.normal(0.0, 0.1, size=(SAMPLE_RATE_HZ // 2,)).astype(np.float32)
        asst_sig = rng.normal(0.0, 0.2, size=(SAMPLE_RATE_HZ // 2,)).astype(np.float32)
        mixed = mix_room_echo(user_sig, asst_sig, gain=0.15, delay_ms=25)
        mel = extract_log_mel_frames(mixed)
        receipt = {
            "schema": "duplex-track-b-stage1-receipt-v1",
            "mode": "dry_run_synthetic",
            "config": asdict(config),
            "projector_binding": binding,
            "freeze_invariants": freeze_report,
            "projected_shape": list(projected.shape),
            "projected_l2_mean": float(np.mean(np.linalg.norm(projected, axis=-1))),
            "echo_mix_peak": float(np.max(np.abs(mixed))),
            "log_mel_shape": list(mel.shape),
            "steps_completed": config.steps,
        }
        (out_dir / "stage1_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    if manifest_path is None:
        raise ValueError("manifest_path is required unless --dry-run-synthetic is set")
    manifest = validate_stage1_manifest(manifest_path)
    records = [
        json.loads(line)
        for line in Path(manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if encoder_path is not None and thinker_path is not None:
        return run_torch_stage1_loop(
            config,
            records,
            out_dir=out_dir,
            encoder_path=encoder_path,
            thinker_path=thinker_path,
        )

    mixed_peaks: list[float] = []
    for rec in records[: min(len(records), config.batch_size)]:
        ch0, sr0 = load_mono_pcm16(Path(rec["ch0_user_wav"]))
        ch1, sr1 = load_mono_pcm16(Path(rec["ch1_assistant_wav"]))
        if sr0 != SAMPLE_RATE_HZ or sr1 != SAMPLE_RATE_HZ:
            raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz audio in {rec['episode_id']}")
        echo_cfg = rec.get("echo_mix") or {}
        if config.echo_augmentation and echo_cfg.get("enabled"):
            mixed = mix_room_echo(
                ch0,
                ch1,
                gain=float(echo_cfg.get("gain", 0.1)),
                delay_ms=int(echo_cfg.get("delay_ms", 25)),
            )
            mixed_peaks.append(float(np.max(np.abs(mixed))))

    receipt = {
        "schema": "duplex-track-b-stage1-receipt-v1",
        "mode": "validated_manifest",
        "config": asdict(config),
        "manifest_track_b_sha256": manifest["track_b_sha256"],
        "records_loaded": len(records),
        "projector_binding": binding,
        "freeze_invariants": freeze_report,
        "echo_mix_peaks": mixed_peaks,
    }
    (out_dir / "stage1_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _load_frozen_qwen_text_core(thinker_path: Path, device):
    """Load the 40-layer Qwen3.6-35B-A3B text core cleanly with missing_keys assertion & dual EOS."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    is_qwen4 = "qwen4" in str(thinker_path).lower()
    tok_kwargs = {"local_files_only": True, "trust_remote_code": True} if is_qwen4 else {"local_files_only": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), fix_mistral_regex=True, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), **tok_kwargs)
    full_cfg = AutoConfig.from_pretrained(str(thinker_path), **tok_kwargs)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "sdpa"
    if device.type == "cuda" and getattr(text_cfg, "model_type", "") == "qwen3_5_moe_text":
        text_cfg._experts_implementation = "grouped_mm"

    core = AutoModelForCausalLM.from_config(text_cfg, torch_dtype=torch.bfloat16, trust_remote_code=is_qwen4)
    index_file = Path(thinker_path) / "model.safetensors.index.json"
    ignored_non_lm: list[str] = []
    if index_file.exists():
        import gc
        from safetensors.torch import safe_open

        # Move empty initialized skeleton straight to target device so CPU RAM isn't duplicated
        # under unified-memory GH200 Slurm cgroups.
        core = core.to(device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_to_keys: dict[str, list[tuple[str, str]]] = {}
        core_state = core.state_dict()
        for src_key, shard in weight_map.items():
            dst_key = (
                src_key.replace("model.language_model.", "model.", 1)
                if src_key.startswith("model.language_model.")
                else src_key
            )
            if dst_key in core_state:
                shard_to_keys.setdefault(shard, []).append((src_key, dst_key))
            else:
                ignored_non_lm.append(src_key)
        loaded_keys: set[str] = set()
        with torch.no_grad():
            for shard, pairs in shard_to_keys.items():
                with safe_open(str(Path(thinker_path) / shard), framework="pt", device=str(device)) as sf:
                    for src_key, dst_key in pairs:
                        core_state[dst_key].copy_(sf.get_tensor(src_key))
                        loaded_keys.add(dst_key)
        missing_keys = [k for k in core_state.keys() if k not in loaded_keys and not k.endswith(".inv_freq")]
        if missing_keys:
            raise RuntimeError(
                f"Missing LM weights loading {thinker_path}: {missing_keys[:10]} "
                f"({len(missing_keys)} total)"
            )
    else:
        core = AutoModelForCausalLM.from_pretrained(
            str(thinker_path), torch_dtype=torch.bfloat16, local_files_only=True
        )
        core = core.to(device)

    gen_cfg_path = Path(thinker_path) / "generation_config.json"
    eos_ids = [248046, 248044]
    if gen_cfg_path.is_file():
        raw_gen = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        raw_eos = raw_gen.get("eos_token_id")
        if isinstance(raw_eos, list) and raw_eos:
            eos_ids = [int(x) for x in raw_eos]
        elif isinstance(raw_eos, int):
            eos_ids = [raw_eos]
    core.generation_config.eos_token_id = eos_ids

    for p in core.parameters():
        p.requires_grad_(False)
    core.eval()
    meta = {
        "num_hidden_layers": int(getattr(text_cfg, "num_hidden_layers", 40)),
        "eos_token_ids": eos_ids,
        "ignored_non_lm_keys": len(ignored_non_lm),
        "missing_keys": 0,
    }
    return core, tokenizer, meta


def _load_portable_ear(encoder_id: str, encoder_path: Path, device, *, lookahead: int = 0):
    """Load a frozen portable streaming audio encoder (Nemotron FastConformer 12.5 Hz or Whisper Turbo)."""
    import torch

    if encoder_id == "nemotron-fastconformer-0.6b":
        from transformers import AutoModel, AutoProcessor

        try:
            processor = AutoProcessor.from_pretrained(str(encoder_path), local_files_only=True)
        except Exception:
            processor = AutoProcessor.from_pretrained(str(encoder_path), local_files_only=True, trust_remote_code=True)
        if hasattr(processor, "set_num_lookahead_tokens"):
            processor.set_num_lookahead_tokens(lookahead)
        try:
            full_model = AutoModel.from_pretrained(
                str(encoder_path), torch_dtype=torch.float32, local_files_only=True
            )
        except Exception:
            full_model = AutoModel.from_pretrained(
                str(encoder_path), torch_dtype=torch.float32, local_files_only=True, trust_remote_code=True
            )
        encoder = full_model.encoder.to(device=device, dtype=torch.float32).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        def encode_wave_16k(wav_16k: np.ndarray, *, max_frames: int | None = None, downsample_k: int = 1):
            inputs = processor(
                wav_16k,
                sampling_rate=16_000,
                is_streaming=False,
                language="en-GB",
                return_tensors="pt",
            )
            feats = inputs["input_features"].to(device=device, dtype=torch.float32)
            feat_lens = inputs.get("attention_mask")
            enc_kwargs = {"attention_mask": feat_lens.to(device=device) if feat_lens is not None else None}
            import inspect

            if "num_lookahead_tokens" in inspect.signature(encoder.forward).parameters:
                enc_kwargs["num_lookahead_tokens"] = lookahead
            with torch.no_grad():
                out = encoder(feats, **enc_kwargs)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if max_frames is not None:
                hidden = hidden[:, :max_frames, :]
            t = hidden.shape[1]
            usable = max(downsample_k, (t // downsample_k) * downsample_k)
            if usable <= t:
                hidden = hidden[:, :usable, :]
            else:
                pad = torch.zeros((hidden.shape[0], downsample_k - t, hidden.shape[2]), device=device, dtype=hidden.dtype)
                hidden = torch.cat([hidden, pad], dim=1)
            return hidden.float()

        return encoder, encode_wave_16k

    from transformers import WhisperFeatureExtractor, WhisperModel

    feat_extractor = WhisperFeatureExtractor.from_pretrained(str(encoder_path), local_files_only=True)
    encoder = WhisperModel.from_pretrained(str(encoder_path), local_files_only=True).encoder.to(
        device=device, dtype=torch.float32
    ).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    def encode_wave_16k(wav_16k: np.ndarray, *, max_frames: int | None = None, downsample_k: int = 8):
        est_frames = max(downsample_k, int(math.ceil(len(wav_16k) / 16000.0 * 50.0)))
        cap = min(1500, ((est_frames + downsample_k - 1) // downsample_k) * downsample_k)
        if max_frames is not None:
            cap = min(cap, max_frames)
        inputs = feat_extractor([wav_16k], sampling_rate=16_000, return_tensors="pt")
        feats = inputs["input_features"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            hidden = encoder(feats).last_hidden_state[:, :cap, :].float()
        return hidden

    return encoder, encode_wave_16k


def _causal_crop_and_resample(rec: dict, *, echo_augmentation: bool, impulse_seed: int | None = None) -> np.ndarray:
    """Load user audio with strictly causal prior-only echo mixing and optional non-speech impulses."""
    from scipy.signal import resample_poly

    if "audio_wav" in rec and "ch0_user_wav" not in rec:
        # Open-speech single-channel record (LibriSpeech FLAC / Common Voice / WAV).
        audio_path = Path(rec["audio_wav"])
        if audio_path.suffix.lower() == ".wav":
            wav, sr = load_mono_pcm16(audio_path)
        else:
            import soundfile as sf

            raw_wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            wav = raw_wav.mean(axis=1) if raw_wav.ndim == 2 else raw_wav
            wav = np.asarray(wav, dtype=np.float32)
        if sr == 16_000:
            return wav.astype(np.float32)
        if sr == 24_000:
            return resample_poly(wav, 2, 3).astype(np.float32)
        return resample_poly(wav, 16_000, sr).astype(np.float32)

    ch0, sr0 = load_mono_pcm16(Path(rec["ch0_user_wav"]))
    ch1_path = rec.get("ch1_assistant_wav")
    echo_cfg = rec.get("echo_mix") or {}
    if echo_augmentation and echo_cfg.get("enabled") and ch1_path:
        ch1, _ = load_mono_pcm16(Path(ch1_path))
        delay_ms = int(echo_cfg.get("delay_ms", 25))
        u_end = int(rec.get("user_end_ms", 0) or 0)
        a_start = int(rec.get("assistant_start_ms", u_end) or u_end)
        # Strict causality: exclude current/future target assistant answer from echo.
        causal_cutoff_ms = max(0, min(a_start, max(0, u_end - delay_ms))) if u_end > 0 else 0
        ch0 = mix_room_echo(
            ch0,
            ch1,
            gain=float(echo_cfg["gain"]),
            delay_ms=delay_ms,
            sample_rate_hz=sr0,
            causal_cutoff_ms=causal_cutoff_ms,
        )
    if impulse_seed is not None:
        ch0 = mix_non_speech_impulses(ch0, seed=impulse_seed, sample_rate_hz=sr0, num_impulses=2)
    if "user_start_ms" in rec and "user_end_ms" in rec:
        s_idx = max(0, int(round(int(rec["user_start_ms"]) * sr0 / 1000.0)))
        e_idx = min(len(ch0), max(s_idx + 1920, int(round(int(rec["user_end_ms"]) * sr0 / 1000.0))))
        ch0 = ch0[s_idx:e_idx]
    crop_ratio = rec.get("crop_ratio")
    if crop_ratio is not None:
        ratio = max(0.15, min(1.0, float(crop_ratio)))
        cut = max(int(round(0.32 * sr0)), int(round(len(ch0) * ratio)))
        ch0 = ch0[: min(len(ch0), cut)]
    if sr0 == 16_000:
        return ch0.astype(np.float32)
    return resample_poly(ch0, 2, 3).astype(np.float32)


def _record_user_transcript(rec: dict) -> str:
    if rec.get("transcript"):
        return str(rec["transcript"]).strip()
    if rec.get("thinker_messages"):
        raw = str(rec["thinker_messages"][-1].get("content", ""))
        if "\n" in raw and raw.startswith("[pause_ms="):
            raw = raw.split("\n", 1)[1]
        if raw.strip():
            return raw.strip()
    return str((rec.get("talker_target") or {}).get("text", "")).strip()


def _apply_chat_prefix_suffix(tokenizer, system_text: str, history: list | tuple = ()):
    messages = [{"role": "system", "content": system_text}]
    for item in history or ():
        if isinstance(item, dict) and item.get("role") and item.get("content") is not None:
            messages.append({"role": str(item["role"]), "content": str(item["content"])})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            messages.append({"role": str(item[0]), "content": str(item[1])})
    messages.append({"role": "user", "content": "__AUDIO__"})
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        template_str = tokenizer.apply_chat_template(
            messages,
            enable_thinking=False,
            **kwargs,
        )
    except TypeError:
        template_str = tokenizer.apply_chat_template(
            messages,
            **kwargs,
        )
    return template_str.split("__AUDIO__", 1)


def _assemble_audio_history_prompt_embeds(
    tokenizer,
    embed_layer,
    system_text: str,
    history_audio_turns: list[dict],
    current_audio_embeds,
    encode_wave_16k,
    projector,
    downsample_k: int,
    device,
):
    """Build zero-ASR multi-turn prompt_embeds: [sys] + [(prior_audio_emb, asst_text)...] + [curr_audio_emb] + [gen]."""
    import torch

    def _emb_txt(txt: str):
        ids = torch.tensor(tokenizer.encode(txt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        return embed_layer(ids).to(torch.bfloat16)

    # Probe Qwen Jinja template boundaries matching live TrackBAudioNativeEngine._assemble_prompt_embeds.
    pair = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_text},
            {"role": "user", "content": "__U__"},
            {"role": "assistant", "content": "__A__"},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    u_prefix_full, rest = pair.split("__U__", 1)
    u_to_a, a_close = rest.split("__A__", 1)
    u_open = "<|im_start|>user\n"
    _, suffix = _apply_chat_prefix_suffix(tokenizer, system_text)
    parts = [_emb_txt(u_prefix_full.removesuffix(u_open))]
    user_open = _emb_txt(u_open)
    for turn in history_audio_turns:
        wav_16k = _causal_crop_and_resample(
            {**turn, "ch0_user_wav": turn["user_wav"]}, echo_augmentation=False,
        )[-16_000 * 15:]
        with torch.no_grad():
            encoded = encode_wave_16k(wav_16k, downsample_k=downsample_k)
        with torch.set_grad_enabled(torch.is_grad_enabled() and projector.training):
            hist_audio_emb = projector(encoded).to(torch.bfloat16)
        reply = track_b_history_reply(turn.get("assistant_text"))
        parts.extend([user_open, hist_audio_emb, _emb_txt(u_to_a + reply + a_close)])
    parts.extend([user_open, current_audio_embeds, _emb_txt(suffix)])
    return torch.cat(parts, dim=1)


def build_hidden_state_talker_bridge(d_thinker: int = 2048, bottleneck_dim: int = 256, d_talker: int = 2048):
    """Build portable Stage 3 Thinker-to-Talker prosody bottleneck bridge (~1M params, Qwen3-TTS 2048-d default)."""
    import torch.nn as nn

    class HiddenStateTalkerBridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_norm = nn.LayerNorm(d_thinker)
            self.down = nn.Linear(d_thinker, bottleneck_dim, bias=False)
            self.act = nn.SiLU()
            self.up = nn.Linear(bottleneck_dim, d_talker, bias=False)
            self.out_norm = nn.LayerNorm(d_talker)

        def forward(self, hidden_states, speaker_embed=None):
            z = self.up(self.act(self.down(self.in_norm(hidden_states))))
            if speaker_embed is not None:
                z = z + speaker_embed
            return self.out_norm(z)

    return HiddenStateTalkerBridge()


def _per_token_topk_kl(s_logp, t_probs):
    """Per-token top-K KL divergence invariant to sequence length T."""
    import torch.nn.functional as F

    return F.kl_div(
        s_logp.reshape(-1, s_logp.shape[-1]),
        t_probs.reshape(-1, t_probs.shape[-1]),
        reduction="batchmean",
    )


def _normalize_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", (text or "").lower())
    return [w for w in cleaned.split() if w]


def _word_error_rate(ref: str, hyp: str) -> tuple[int, int]:
    """Return (levenshtein_edits, ref_word_count)."""
    r = _normalize_words(ref)
    h = _normalize_words(hyp)
    if not r:
        return len(h), 0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[len(h)], len(r)


def _eval_wer_summary(rows: list[dict]) -> dict:
    total_edits = 0
    total_ref = 0
    total_overlap = 0.0
    for row in rows:
        ref = str(row.get("expected_transcript", ""))
        hyp = str(row.get("generated_transcript", ""))
        edits, ref_n = _word_error_rate(ref, hyp)
        total_edits += edits
        total_ref += ref_n
        r_set = set(_normalize_words(ref))
        h_set = set(_normalize_words(hyp))
        if r_set:
            total_overlap += len(r_set & h_set) / float(len(r_set))
    n = max(1, len(rows))
    return {
        "eval_wer": round(total_edits / float(max(1, total_ref)), 4),
        "eval_word_overlap": round(total_overlap / float(n), 4),
        "eval_eos_rate": round(sum(1 for r in rows if r.get("stopped_on_eos")) / float(n), 4),
    }


def run_torch_stage1_kl_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    out_dir: Path,
    encoder_path: Path,
    thinker_path: Path,
    eval_records: list[dict] | None = None,
    stage1_checkpoint: Path | None = None,
    grad_accum: int = 4,
    kl_weight: float = 0.1,
    kl_topk: int = 64,
    lookahead: int = 0,
    eval_samples: int = 16,
    save_every_steps: int = 250,
    system_prompt: str = "Transcribe accurately in natural British English.",
) -> dict:
    """Train Portable Ear Bridge via joint Transcript Causal CE + Frozen-v9b Top-K KL Logit Distillation."""
    import random
    import time
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    if not records:
        raise ValueError("Expected non-empty Track B records for Stage 1 KL alignment")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_dist = world_size > 1
    if use_dist and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    is_main = rank == 0
    out_dir = Path(out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if use_dist:
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        # Pre-warm NCCL comm buffers while VRAM is free (avoids ncclCuMemAlloc OOM after 70GB model load).
        _warm = torch.zeros(1, device=device)
        dist.all_reduce(_warm, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        del _warm
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(config.seed)
    rng = random.Random(config.seed + rank * 10007)

    try:
        proj_cfg = ProjectorConfig(
            encoder_id=config.encoder_id,
            thinker_id=config.thinker_id,
            downsample_factor=config.downsample_factor,
            hidden_dim=config.hidden_dim,
            projector_act=config.projector_act,
        )
        binding = projector_binding_receipt(proj_cfg)
        projector = build_torch_audio_projector(proj_cfg).to(device)
        if stage1_checkpoint is not None and Path(stage1_checkpoint).is_file():
            ckpt_data = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
            projector.load_state_dict(ckpt_data.get("state_dict") or ckpt_data["projector_state_dict"])
        projector.train()

        ear_encoder, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device, lookahead=lookahead)
        if use_dist:
            for r in range(world_size):
                if rank == r:
                    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
                    torch.cuda.empty_cache()
                dist.barrier()
        else:
            core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
        core.train()
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(core, "enable_input_require_grads"):
            core.enable_input_require_grads()
        embed_layer = core.get_input_embeddings()

        named_params = [
            *[(f"audio_encoder.{n}", p.requires_grad) for n, p in ear_encoder.named_parameters()],
            *[(f"audio_projector.{n}", p.requires_grad) for n, p in projector.named_parameters()],
            *[(n, p.requires_grad) for n, p in list(core.named_parameters())[:20]],
        ]
        freeze_report = verify_freeze_invariants(named_params, stage=1)

        # Strictly separate held-out eval rows from shuffled training pool.
        if eval_records:
            train_recs_all = list(records)
            eval_recs = list(eval_records)[:eval_samples]
            holdout_n = len(eval_recs)
        else:
            order = list(records)
            random.Random(config.seed).shuffle(order)
            holdout_n = min(max(1, eval_samples), max(1, len(order) // 10)) if len(order) >= 8 else 0
            eval_recs = order[:holdout_n] if holdout_n else order[-min(eval_samples, len(order)):]
            train_recs_all = order[holdout_n:] if holdout_n else order

        train_recs = train_recs_all[rank::world_size] if use_dist else train_recs_all
        if not train_recs:
            train_recs = train_recs_all

        prefix_text, suffix_text = _apply_chat_prefix_suffix(tokenizer, system_prompt)
        prefix_ids = torch.tensor(tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        suffix_ids = torch.tensor(tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            prefix_emb = embed_layer(prefix_ids).to(torch.bfloat16)
            suffix_emb = embed_layer(suffix_ids).to(torch.bfloat16)

        eos_str = tokenizer.eos_token or "<|im_end|>"
        optimizer = torch.optim.AdamW(projector.parameters(), lr=config.learning_rate, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps),
        )

        k = config.downsample_factor
        loss_history: list[float] = []
        ce_history: list[float] = []
        kl_history: list[float] = []
        pool: list[dict] = []
        ckpt_path = out_dir / "projector_aligned.pt"
        receipt_path = out_dir / "stage1_kl_receipt.json"
        t0 = time.monotonic()

        def _save_snapshot(steps_done: int, eval_results: list[dict]) -> dict:
            torch.save({"state_dict": projector.state_dict(), "projector_binding": binding, "core_meta": core_meta, "steps_completed": steps_done}, ckpt_path)
            metrics = _eval_wer_summary(eval_results) if eval_results else {}
            receipt = {
                "schema": "duplex-track-b-stage1-kl-receipt-v1",
                "mode": "torch_stage1_kl_align",
                "config": asdict(config),
                "core_meta": core_meta,
                "world_size": world_size,
                "grad_accum": grad_accum,
                "effective_utterances_per_step": world_size * grad_accum,
                "kl_weight": kl_weight,
                "kl_topk": kl_topk,
                "kl_normalization": "per_token_batchmean",
                "lookahead": lookahead,
                "system_prompt": system_prompt,
                "train_records_total": len(train_recs_all),
                "eval_records": len(eval_recs),
                "external_eval_manifest": bool(eval_records),
                "projector_binding": binding,
                "freeze_invariants": freeze_report,
                "steps_completed": steps_done,
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "initial_loss": loss_history[0] if loss_history else None,
                "final_loss": loss_history[-1] if loss_history else None,
                "initial_ce": ce_history[0] if ce_history else None,
                "final_ce": ce_history[-1] if ce_history else None,
                "initial_kl": kl_history[0] if kl_history else None,
                "final_kl": kl_history[-1] if kl_history else None,
                **metrics,
                "loss_history": loss_history,
                "ce_history": ce_history,
                "kl_history": kl_history,
                "held_out_generations": eval_results,
                "projector_checkpoint": str(ckpt_path),
                "projector_sha256": _sha256_file(ckpt_path),
            }
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            return receipt

        if is_main:
            print(
                f"[stage1-kl] starting encoder={config.encoder_id} k={k} world_size={world_size} "
                f"grad_accum={grad_accum} steps={config.steps} lr={config.learning_rate} "
                f"kl_weight={kl_weight} train_total={len(train_recs_all)} eval={len(eval_recs)}",
                flush=True,
            )

        for step in range(config.steps):
            optimizer.zero_grad(set_to_none=True)
            step_loss = step_ce = step_kl = 0.0
            for micro in range(grad_accum):
                if not pool:
                    pool = list(train_recs)
                    rng.shuffle(pool)
                rec = pool.pop()
                step_seed = (step * grad_accum + micro) * world_size + rank
                wav_16k = _causal_crop_and_resample(
                    rec,
                    echo_augmentation=config.echo_augmentation,
                    impulse_seed=step_seed if step_seed % 4 == 0 else None,
                )
                enc_out = encode_wave_16k(wav_16k, downsample_k=k)
                audio_embeds = projector(enc_out).to(torch.bfloat16)

                transcript = _record_user_transcript(rec)
                target_str = transcript + eos_str
                target_ids = torch.tensor(tokenizer.encode(target_str, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    target_emb = embed_layer(target_ids).to(torch.bfloat16)
                    teacher_in_ids = torch.tensor(tokenizer.encode(transcript, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
                    teacher_in_emb = embed_layer(teacher_in_ids).to(torch.bfloat16)

                # Student forward: [prefix, audio_embeds, suffix, target_emb]
                s_in = torch.cat([prefix_emb, audio_embeds, suffix_emb, target_emb], dim=1)
                ignore_len = prefix_emb.shape[1] + audio_embeds.shape[1] + suffix_emb.shape[1]
                labels = torch.cat([torch.full((1, ignore_len), -100, dtype=torch.long, device=device), target_ids], dim=1)
                s_out = core(inputs_embeds=s_in, labels=labels, use_cache=False)
                ce_loss = s_out.loss

                kl_val = torch.zeros((), device=device, dtype=torch.float32)
                if kl_weight > 0.0 and teacher_in_ids.shape[1] > 0:
                    with torch.no_grad():
                        t_in = torch.cat([prefix_emb, teacher_in_emb, suffix_emb, target_emb], dim=1)
                        t_logits = core(inputs_embeds=t_in, use_cache=False).logits
                        t_pos = t_logits[:, t_in.shape[1] - target_ids.shape[1] - 1 : t_in.shape[1] - 1, :]
                        top_vals, top_idx = torch.topk(t_pos.float(), k=min(kl_topk, t_pos.shape[-1]), dim=-1)
                        t_probs = F.softmax(top_vals, dim=-1)
                    s_pos = s_out.logits[:, s_in.shape[1] - target_ids.shape[1] - 1 : s_in.shape[1] - 1, :].float()
                    s_gathered = torch.gather(s_pos, dim=-1, index=top_idx)
                    s_logp = F.log_softmax(s_gathered, dim=-1)
                    kl_val = _per_token_topk_kl(s_logp, t_probs)

                loss = ((1.0 - kl_weight) * ce_loss + kl_weight * kl_val) / float(grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                step_ce += float(ce_loss.item()) / float(grad_accum)
                step_kl += float(kl_val.item()) / float(grad_accum)

            if use_dist:
                for p in projector.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(float(world_size))
                metrics_t = torch.tensor([step_loss, step_ce, step_kl], dtype=torch.float32, device=device)
                dist.all_reduce(metrics_t, op=dist.ReduceOp.SUM)
                metrics_t.div_(float(world_size))
                step_loss, step_ce, step_kl = [float(x) for x in metrics_t.tolist()]

            torch.nn.utils.clip_grad_norm_(projector.parameters(), config.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            loss_history.append(round(step_loss, 6))
            ce_history.append(round(step_ce, 6))
            kl_history.append(round(step_kl, 6))

            step_num = step + 1
            if is_main and (step_num == 1 or step_num % 25 == 0 or step_num == config.steps):
                elapsed = time.monotonic() - t0
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"[stage1-kl] step {step_num}/{config.steps} loss={step_loss:.4f} ce={step_ce:.4f} "
                    f"kl={step_kl:.4f} lr={lr_now:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            if is_main and save_every_steps > 0 and step_num % save_every_steps == 0 and step_num < config.steps:
                _save_snapshot(step_num, [])

        receipt: dict = {}
        if is_main:
            projector.eval()
            core.eval()
            core.gradient_checkpointing_disable()
            eval_results: list[dict] = []
            eos_set = set(core_meta["eos_token_ids"])
            for i, rec in enumerate(eval_recs[:eval_samples]):
                with torch.no_grad():
                    wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
                    audio_embeds = projector(encode_wave_16k(wav_16k, downsample_k=k)).to(torch.bfloat16)
                    prompt_embeds = torch.cat([prefix_emb, audio_embeds, suffix_emb], dim=1)
                    attn_mask = torch.ones((1, prompt_embeds.shape[1]), dtype=torch.long, device=device)
                    gen_ids = core.generate(
                        inputs_embeds=prompt_embeds,
                        attention_mask=attn_mask,
                        max_new_tokens=64,
                        do_sample=False,
                        eos_token_id=core_meta["eos_token_ids"],
                    )
                out_toks = gen_ids[0].tolist()
                stopped_on_eos = any(tok in eos_set for tok in out_toks)
                eval_results.append({
                    "episode_id": rec.get("episode_id", f"eval-{i}"),
                    "expected_transcript": _record_user_transcript(rec),
                    "generated_transcript": tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip(),
                    "stopped_on_eos": stopped_on_eos,
                    "held_out": bool(holdout_n > 0 or eval_records),
                })
            receipt = _save_snapshot(config.steps, eval_results)
            print(
                f"[stage1-kl] DONE steps={config.steps} final_ce={receipt['final_ce']} final_kl={receipt['final_kl']} "
                f"eval_wer={receipt.get('eval_wer')} eval_word_overlap={receipt.get('eval_word_overlap')} "
                f"eval_eos_rate={receipt.get('eval_eos_rate')}",
                flush=True,
            )
        if use_dist:
            dist.barrier()
        return receipt
    finally:
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()


_SPOKEN_ONES = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_SPOKEN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def _spoken_number_values(text: str) -> set[str]:
    """Extract numeric strings from both digits and English spoken-word phrases (e.g. 'one hundred and ninety-eight')."""
    vals: set[str] = set()
    cleaned = (text or "").lower().replace(",", "")
    for m in re.findall(r"\b\d+(?:\.\d+)?\b", cleaned):
        vals.add(m)
    tokens = re.findall(r"[a-z]+|\d+", cleaned)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _SPOKEN_ONES or tok in _SPOKEN_TENS:
            total = 0
            current = 0
            j = i
            matched = False
            while j < len(tokens):
                w = tokens[j]
                if w == "and" and matched:
                    j += 1
                    continue
                if w in _SPOKEN_ONES:
                    current += _SPOKEN_ONES[w]
                    matched = True
                elif w in _SPOKEN_TENS:
                    current += _SPOKEN_TENS[w]
                    matched = True
                elif w == "hundred":
                    current = (current or 1) * 100
                    matched = True
                elif w == "thousand":
                    total += (current or 1) * 1000
                    current = 0
                    matched = True
                else:
                    break
                j += 1
            if matched:
                vals.add(str(total + current))
                i = max(i + 1, j)
                continue
        i += 1
    return vals


def _spoken_compact_entity(text: str) -> str:
    """Convert spoken single digits ('zero'..'nine') to digits and strip punctuation/spaces for entity matching."""
    single_map = {
        "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": 8, "nine": "9",
    }
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = [str(single_map[t]) if t in single_map else t for t in toks]
    return "".join(out)


def score_spoken_qa_row(rec: dict, generated_text: str) -> dict:
    """Deterministic zero-download scorer for the Track B Spoken-Intelligence benchmark."""
    cat = str(rec.get("category") or "general_qa")
    gen = (generated_text or "").strip()
    gen_low = gen.lower()
    src_low = str(rec.get("transcript") or "").lower().strip()
    non_echo = False
    if gen_low:
        src_words = set(_normalize_words(src_low))
        gen_words = set(_normalize_words(gen_low))
        # Treat as echo if >= 75% of the prompt's content words are repeated and answer keywords are absent
        overlap = len(src_words & gen_words) / float(max(1, len(src_words)))
        non_echo = overlap < 0.75 or cat == "uk_entity"

    correct = False
    if cat == "arithmetic":
        ans = str(rec.get("expected_answer") or "").strip()
        ans_norm = re.sub(r"[^0-9]", "", ans)
        gen_nums = _spoken_number_values(gen)
        correct = bool(ans_norm and ans_norm in gen_nums)
        if correct:
            non_echo = True
    elif cat == "uk_entity":
        canon = re.sub(r"[^a-z0-9]", "", str(rec.get("expected_answer") or "").lower())
        gen_compact = re.sub(r"[^a-z0-9]", "", gen_low)
        gen_spoken_compact = _spoken_compact_entity(gen)
        correct = bool(canon and (canon in gen_compact or canon in gen_spoken_compact))
    else:
        kws = [str(k).lower().strip() for k in (rec.get("keywords") or []) if str(k).strip()]
        gen_no_commas = gen_low.replace(",", "")
        correct = bool(kws and any(k in gen_low or k in gen_no_commas for k in kws))
        if correct:
            non_echo = True
    return {
        "id": str(rec.get("id") or ""),
        "category": cat,
        "correct": bool(correct),
        "non_echo": bool(non_echo),
        "generated": gen,
        "expected": str(rec.get("expected_answer") or ""),
    }


def run_torch_stage15_distill_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    out_dir: Path,
    encoder_path: Path,
    thinker_path: Path,
    stage1_checkpoint: Path,
    replay_records: list[dict] | None = None,
    replay_ratio: float = 0.30,
    grad_accum: int = 4,
    kl_weight: float = 0.5,
    kl_topk: int = 64,
    save_every_steps: int = 250,
    default_system_prompt: str = "You are a warm, sharp, natural British voice assistant. Answer directly and concisely in plain spoken English (1-2 sentences).",
    asr_system_prompt: str = "Transcribe accurately in natural British English.",
) -> dict:
    """Stage 1.5 Conversational KL Distillation: keep bf16-pref-v9b 100% frozen, align EarBridge for QA/reasoning + ASR replay."""
    import random
    import time
    import torch
    import torch.nn.functional as F

    if not records:
        raise ValueError("Expected non-empty conversational records for Stage 1.5 distillation")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    binding = projector_binding_receipt(proj_cfg)
    projector = build_torch_audio_projector(proj_cfg).to(device)
    ckpt_data = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
    projector.load_state_dict(ckpt_data.get("state_dict") or ckpt_data["projector_state_dict"])
    projector.train()

    ear_encoder, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device)
    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
    core.train()
    core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(core, "enable_input_require_grads"):
        core.enable_input_require_grads()
    embed_layer = core.get_input_embeddings()

    named_params = [
        *[(f"audio_encoder.{n}", p.requires_grad) for n, p in ear_encoder.named_parameters()],
        *[(f"audio_projector.{n}", p.requires_grad) for n, p in projector.named_parameters()],
        *[(n, p.requires_grad) for n, p in list(core.named_parameters())[:20]],
    ]
    freeze_report = verify_freeze_invariants(named_params, stage=1)

    prefix_cache: dict[str, tuple] = {}

    def _get_ps(sys_txt: str):
        if sys_txt not in prefix_cache:
            pt, st = _apply_chat_prefix_suffix(tokenizer, sys_txt)
            pids = torch.tensor(tokenizer.encode(pt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            sids = torch.tensor(tokenizer.encode(st, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                prefix_cache[sys_txt] = (
                    embed_layer(pids).to(torch.bfloat16),
                    embed_layer(sids).to(torch.bfloat16),
                )
        return prefix_cache[sys_txt]

    eos_str = tokenizer.eos_token or "<|im_end|>"
    optimizer = torch.optim.AdamW(projector.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps)
    )

    k = config.downsample_factor
    loss_history: list[float] = []
    ce_history: list[float] = []
    kl_history: list[float] = []
    qa_pool: list[dict] = []
    rp_pool: list[dict] = []
    ckpt_path = out_dir / "projector_aligned.pt"
    receipt_path = out_dir / "stage15_distill_receipt.json"
    t0 = time.monotonic()

    print(
        f"[stage15-distill] start steps={config.steps} grad_accum={grad_accum} lr={config.learning_rate} "
        f"kl_weight={kl_weight} replay_ratio={replay_ratio} qa_rows={len(records)} replay_rows={len(replay_records or [])}",
        flush=True,
    )

    def _save(steps_done: int) -> dict:
        torch.save(
            {
                "state_dict": projector.state_dict(),
                "projector_binding": binding,
                "core_meta": core_meta,
                "steps_completed": steps_done,
                "stage": "stage15-distill",
            },
            ckpt_path,
        )
        receipt = {
            "schema": "duplex-track-b-stage15-distill-receipt-v1",
            "config": asdict(config),
            "core_meta": core_meta,
            "stage1_checkpoint": str(stage1_checkpoint),
            "stage1_checkpoint_sha256": _sha256_file(stage1_checkpoint),
            "freeze_invariants": freeze_report,
            "kl_weight": kl_weight,
            "kl_topk": kl_topk,
            "replay_ratio": replay_ratio,
            "qa_rows": len(records),
            "replay_rows": len(replay_records or []),
            "steps_completed": steps_done,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "initial_loss": loss_history[0] if loss_history else None,
            "final_loss": loss_history[-1] if loss_history else None,
            "initial_ce": ce_history[0] if ce_history else None,
            "final_ce": ce_history[-1] if ce_history else None,
            "initial_kl": kl_history[0] if kl_history else None,
            "final_kl": kl_history[-1] if kl_history else None,
            "loss_history": loss_history,
            "ce_history": ce_history,
            "kl_history": kl_history,
            "projector_checkpoint": str(ckpt_path),
            "projector_sha256": _sha256_file(ckpt_path),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = step_ce = step_kl = 0.0
        for micro in range(grad_accum):
            use_replay = bool(replay_records) and (rng.random() < replay_ratio)
            if use_replay:
                if not rp_pool:
                    rp_pool = list(replay_records)
                    rng.shuffle(rp_pool)
                rec = rp_pool.pop()
                sys_txt = asr_system_prompt
                transcript = _record_user_transcript(rec)
                reply_txt = transcript
            else:
                if not qa_pool:
                    qa_pool = list(records)
                    rng.shuffle(qa_pool)
                rec = qa_pool.pop()
                sys_txt = str(rec.get("system_prompt") or default_system_prompt)
                transcript = _record_user_transcript(rec)
                reply_txt = str(rec.get("teacher_reply") or transcript).strip()

            prefix_emb, suffix_emb = _get_ps(sys_txt)
            step_seed = step * grad_accum + micro
            wav_16k = _causal_crop_and_resample(
                rec,
                echo_augmentation=bool(rec.get("echo_mix", {}).get("enabled", False)),
                impulse_seed=step_seed if step_seed % 5 == 0 else None,
            )
            enc_out = encode_wave_16k(wav_16k, downsample_k=k)
            audio_embeds = projector(enc_out).to(torch.bfloat16)

            target_str = reply_txt + eos_str
            target_ids = torch.tensor(tokenizer.encode(target_str, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                target_emb = embed_layer(target_ids).to(torch.bfloat16)
                teacher_in_ids = torch.tensor(tokenizer.encode(transcript, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
                teacher_in_emb = embed_layer(teacher_in_ids).to(torch.bfloat16)

            s_in = torch.cat([prefix_emb, audio_embeds, suffix_emb, target_emb], dim=1)
            ignore_len = prefix_emb.shape[1] + audio_embeds.shape[1] + suffix_emb.shape[1]
            labels = torch.cat([torch.full((1, ignore_len), -100, dtype=torch.long, device=device), target_ids], dim=1)
            s_out = core(inputs_embeds=s_in, labels=labels, use_cache=False)
            ce_loss = s_out.loss

            kl_val = torch.zeros((), device=device, dtype=torch.float32)
            if kl_weight > 0.0 and teacher_in_ids.shape[1] > 0:
                with torch.no_grad():
                    t_in = torch.cat([prefix_emb, teacher_in_emb, suffix_emb, target_emb], dim=1)
                    t_logits = core(inputs_embeds=t_in, use_cache=False).logits
                    t_pos = t_logits[:, t_in.shape[1] - target_ids.shape[1] - 1 : t_in.shape[1] - 1, :]
                    top_vals, top_idx = torch.topk(t_pos.float(), k=min(kl_topk, t_pos.shape[-1]), dim=-1)
                    t_probs = F.softmax(top_vals, dim=-1)
                s_pos = s_out.logits[:, s_in.shape[1] - target_ids.shape[1] - 1 : s_in.shape[1] - 1, :].float()
                s_gathered = torch.gather(s_pos, dim=-1, index=top_idx)
                s_logp = F.log_softmax(s_gathered, dim=-1)
                kl_val = _per_token_topk_kl(s_logp, t_probs)

            loss = ((1.0 - kl_weight) * ce_loss + kl_weight * kl_val) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            step_ce += float(ce_loss.item()) / float(grad_accum)
            step_kl += float(kl_val.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(projector.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        loss_history.append(round(step_loss, 6))
        ce_history.append(round(step_ce, 6))
        kl_history.append(round(step_kl, 6))

        step_num = step + 1
        if step_num == 1 or step_num % 25 == 0 or step_num == config.steps:
            elapsed = time.monotonic() - t0
            print(
                f"[stage15-distill] step {step_num}/{config.steps} loss={step_loss:.4f} ce={step_ce:.4f} "
                f"kl={step_kl:.4f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if save_every_steps > 0 and step_num % save_every_steps == 0 and step_num < config.steps:
            _save(step_num)

    return _save(config.steps)


def run_spoken_intelligence_eval(
    config: TrackBStage1Config,
    eval_records: list[dict],
    *,
    checkpoint: Path,
    encoder_path: Path,
    thinker_path: Path,
    out_dir: Path,
    system_prompt: str = SYSTEM_TRACK_B_AUDIO_NATIVE,
    stage2_bundle: Path | None = None,
    max_new_tokens: int = 48,
) -> dict:
    """Evaluate any Track B checkpoint (Stage 1.5 zero-LoRA or Stage 2 LoRA) on unseen spoken QA/math/entities."""
    import time
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    projector = build_torch_audio_projector(proj_cfg).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    projector.load_state_dict(ckpt.get("state_dict") or ckpt["projector_state_dict"])
    projector.eval()

    _, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device)
    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
    ensure_track_b_action_tokens(tokenizer, core.get_input_embeddings().weight.size(0))
    wrapped_lora = 0
    if stage2_bundle is not None and Path(stage2_bundle).is_file():
        b_data = torch.load(stage2_bundle, map_location=device, weights_only=True)
        if "action_rows" in b_data:
            ensure_track_b_action_tokens(tokenizer, core.get_input_embeddings().weight.size(0))
        wrapped_lora = apply_stage2_lora_bundle(core, b_data, device, alpha=1.0)
    core.eval()
    embed_layer = core.get_input_embeddings()
    eos_set = set(core_meta["eos_token_ids"])

    pt, st = _apply_chat_prefix_suffix(tokenizer, system_prompt)
    p_ids = torch.tensor(tokenizer.encode(pt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    s_ids = torch.tensor(tokenizer.encode(st, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        prefix_emb = embed_layer(p_ids).to(torch.bfloat16)
        suffix_emb = embed_layer(s_ids).to(torch.bfloat16)

    rows = []
    for rec in eval_records:
        wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.no_grad():
            enc_out = encode_wave_16k(wav_16k, downsample_k=config.downsample_factor)
            audio_embeds = projector(enc_out).to(torch.bfloat16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.monotonic()
        with torch.no_grad():
            inp = torch.cat([prefix_emb, audio_embeds, suffix_emb], dim=1)
            mask = torch.ones((1, inp.shape[1]), dtype=torch.long, device=device)
            gen_ids = core.generate(
                inputs_embeds=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=core_meta["eos_token_ids"],
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.monotonic()
        toks = gen_ids[0].tolist()
        gen_txt = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        scored = score_spoken_qa_row(rec, gen_txt)
        scored["raw_decoded"] = tokenizer.decode(gen_ids[0], skip_special_tokens=False).strip()
        scored["stopped_on_eos"] = any(tok in eos_set for tok in toks)
        scored["ear_ms"] = round((t1 - t0) * 1000.0, 1)
        scored["thinker_ms"] = round((t2 - t1) * 1000.0, 1)
        rows.append(scored)

    def _rate(subset, key):
        return round(sum(1 for r in subset if r[key]) / float(max(1, len(subset))), 4)

    math_rows = [r for r in rows if r["category"] == "arithmetic"]
    qa_rows = [r for r in rows if r["category"] == "general_qa"]
    ent_rows = [r for r in rows if r["category"] == "uk_entity"]
    lat_rows = rows[1:] if len(rows) > 1 else rows
    receipt = {
        "schema": "duplex-track-b-spoken-qa-eval-v1",
        "system_prompt": system_prompt,
        "control_counts": {t: sum(t in r["raw_decoded"] for r in rows)
                           for t in ("<|wait|>", "<|backchannel|>", "<|stay_silent|>", "<|delegate|>")},
        "checkpoint": str(checkpoint),
        "stage2_bundle": str(stage2_bundle) if stage2_bundle else None,
        "wrapped_lora_count": wrapped_lora,
        "total_rows": len(rows),
        "arithmetic_accuracy": _rate(math_rows, "correct"),
        "qa_keyword_accuracy": _rate(qa_rows, "correct"),
        "qa_non_echo_rate": _rate(qa_rows, "non_echo"),
        "entity_exact_match": _rate(ent_rows, "correct"),
        "overall_non_echo_rate": _rate(rows, "non_echo"),
        "eos_rate": _rate(rows, "stopped_on_eos"),
        "median_ear_ms": round(float(np.median([r["ear_ms"] for r in lat_rows])), 1) if lat_rows else 0.0,
        "median_thinker_ms": round(float(np.median([r["thinker_ms"] for r in lat_rows])), 1) if lat_rows else 0.0,
        "rows": rows,
    }
    (out_dir / "spoken_qa_eval_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def copy_action_rows(weight, rows):
    """Copy the effective control rows into an unwrapped model or a fusion shard."""
    import torch

    view = weight[TRACK_B_ACTION_TOKEN_IDS[0]:TRACK_B_ACTION_TOKEN_IDS[-1] + 1]
    if view.shape != rows.shape or rows.size(0) != 4 or not torch.isfinite(rows).all():
        raise ValueError("Invalid Track B effective rows")
    with torch.no_grad():
        view.copy_(rows)


def install_action_rows(core, tokenizer):
    """Keep base weights immutable and optimize four FP32 deltas per matrix."""
    import torch
    from torch import nn

    base = core.get_input_embeddings()
    ensure_track_b_action_tokens(tokenizer, base.weight.size(0))
    if core.lm_head.weight.shape != base.weight.shape:
        raise ValueError("Track B input/output vocabulary mismatch")
    first = TRACK_B_ACTION_TOKEN_IDS[0]

    class ActionRows(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.base = layer.requires_grad_(False)
            weight = layer.weight.detach()
            initial = torch.zeros_like(weight[first:first + 4], dtype=torch.float32)
            for i, phrase in enumerate(("stay silent", "delegate"), 2):
                ids = tokenizer.encode(phrase, add_special_tokens=False)
                initial[i] = weight[ids].float().mean(0) - weight[first + i].float()
            self.action_delta = nn.Parameter(initial)
            self.enabled = True

        @property
        def weight(self):
            return self.base.weight

        def effective(self):
            return (self.weight[first:first + 4].float() + self.action_delta).to(self.weight.dtype)

        def restore(self, rows):
            with torch.no_grad():
                self.action_delta.copy_(rows.float() - self.weight[first:first + 4].float())

    class ActionEmbedding(ActionRows):
        def forward(self, ids):
            if not self.enabled:
                return self.base(ids)
            offsets = ids - first
            selected = self.effective()[offsets.clamp(0, 3)]
            return torch.where(((offsets >= 0) & (offsets < 4)).unsqueeze(-1), selected, self.base(ids))

    class ActionOutput(ActionRows):
        def forward(self, hidden):
            logits = self.base(hidden)
            if self.enabled:
                logits[..., first:first + 4] = nn.functional.linear(hidden, self.effective())
            return logits

    core.set_input_embeddings(ActionEmbedding(base))
    core.lm_head = ActionOutput(core.lm_head)
    return core.get_input_embeddings(), core.lm_head


def effective_action_rows(core):
    return {key: module.effective().detach().cpu() for key, module in (
        ("embed_tokens", core.get_input_embeddings()), ("lm_head", core.lm_head))}


def contrastive_target_loss(chosen_ce, rejected_ce, *, lambda_contrast=0.3, margin=1.0):
    """Each CE is the negative average response log probability including EOS."""
    from torch.nn.functional import softplus

    return chosen_ce + lambda_contrast * softplus(margin + chosen_ce - rejected_ce)



def _stage2_replay_target(rec: dict) -> tuple[str, str]:
    """Identify conversational replay before falling back to a transcription task."""
    transcript = _record_user_transcript(rec)
    for key in ("teacher_reply", "thinker_target"):
        reply = str(rec.get(key) or "").strip()
        if reply and (reply != transcript or not rec.get("transcript") and not rec.get("thinker_messages")):
            return SYSTEM_TRACK_B_AUDIO_NATIVE, reply
    return "Transcribe accurately in natural British English.", transcript


def _stage2_action_group(params, learning_rate: float) -> dict:
    return {"params": params, "lr": learning_rate, "weight_decay": 0.01}

GROUNDING_TRANSCRIPTION = "Transcribe accurately in natural British English."
_STAGE2_FOILS = frozenset({
    "<|stay_silent|>", "<|wait|>", "<|backchannel|>", "<|delegate|>",
    "Understood.", "Yes.", "I'll work that out for you.",
})


def _stage2_foils(rec):
    foils = rec.get("rejected_targets", [])
    if not isinstance(foils, list):
        raise ValueError("rejected_targets must be a list")
    if "rejected_target" in rec:
        foils = [*foils, rec["rejected_target"]]
    if any(not isinstance(f, str) or f not in _STAGE2_FOILS for f in foils):
        raise ValueError(f"Unsafe Stage 2 unlikelihood foil in {rec.get('episode_id')}")
    return foils


def _check_stage2_foils(records):
    for rec in records:
        _stage2_foils(rec)


def first_token_margin_loss(first_logits, chosen_id, rejected_ids, *, lambda_contrast=0.35, margin=2.0):
    """Compare distinct actions at the first position without scoring foil suffixes."""
    from torch.nn.functional import softplus

    ids = sorted(set(rejected_ids) - {chosen_id})
    if not ids:
        return first_logits[..., chosen_id].float().sum() * 0.0
    lp = first_logits.float().log_softmax(-1)
    return lambda_contrast * softplus(margin + lp[..., ids] - lp[..., chosen_id, None]).mean()


STAGE15_QA_SYSTEM = (
    "You are a warm, sharp, natural British voice assistant. Answer directly and "
    "concisely in plain spoken English (1-2 sentences)."
)


def action_group_margin_loss(first_logits, chosen_id, rejected_ids, *, lambda_contrast=0.40, margin=2.0):
    """One independent margin per competing floor action, with speech pooled over words."""
    import torch
    from torch.nn.functional import softplus

    vocab = first_logits.size(-1)
    controls = {i for i in TRACK_B_ACTION_TOKEN_IDS if i < vocab}
    rejected = set(rejected_ids) - {chosen_id}
    zero = first_logits[..., chosen_id].float().sum() * 0
    if not rejected or not controls:
        return zero
    lp = first_logits.float().log_softmax(-1)
    alternatives = [lp[..., i] for i in sorted(rejected & controls)]
    chosen_control = chosen_id in controls
    if not chosen_control or rejected - controls:
        # This reduction is only used in the training loss. Never change the model logits.
        speech = lp.clone()
        speech[..., sorted(controls)] = -torch.inf
        lp_speak = torch.logsumexp(speech, dim=-1)
        if chosen_control:
            alternatives.append(lp_speak)
    if not alternatives:
        return zero
    positive = lp[..., chosen_id] if chosen_control else lp_speak
    gaps = torch.stack(alternatives, dim=-1) - positive.unsqueeze(-1)
    return lambda_contrast * softplus(margin + gaps).sum(dim=-1).mean()


def _delegate_query_start(tokenizer, target_ids):
    """Find the boundary in actual response tokens, including merged space/punctuation tokens."""
    ids = target_ids[0].tolist()
    for i in range(1, len(ids)):
        if "||" in tokenizer.decode(ids[:i], skip_special_tokens=False):
            if tokenizer.decode(ids[i:], skip_special_tokens=True).strip():
                return i
            break
    return None


def _digit_token_ids(tokenizer, vocab_size, device):
    """Build once per training run from decoded pieces, including multi-digit tokens."""
    import torch

    excluded = set(tokenizer.all_special_ids) | set(TRACK_B_ACTION_TOKEN_IDS)
    def numeric_piece(i):
        piece = tokenizer.decode([i])
        return any("0" <= c <= "9" for c in piece) or piece.strip().lower() in _NUMBER_WORDS

    ids = [i for i in sorted(set(tokenizer.get_vocab().values()) - excluded)
           if 0 <= i < vocab_size and numeric_piece(i)]
    return torch.tensor(ids, dtype=torch.long, device=device)


def bridge_digit_unlikelihood(bridge_logits, digit_token_ids, weight=0.25):
    """Penalize digit mass only on teacher-forced bridge and separator positions."""
    import torch

    lp = bridge_logits.float().log_softmax(-1)
    digits = torch.as_tensor(digit_token_ids, dtype=torch.long, device=lp.device)
    p_digit = lp.index_select(-1, digits).exp().sum(-1).clamp(max=1.0 - 1e-6)
    return -weight * torch.log1p(-p_digit).mean()


def _position_loss(logits, ids, target, rejected_ids, *, partition=None, query_start=None,
                   digit_token_ids=None, armed_silence=False):
    from torch.nn.functional import cross_entropy

    z, y = logits[0].float(), ids[0]
    armed = armed_silence and target.strip() == "<|stay_silent|>"
    margin = action_group_margin_loss(z[0], int(y[0]), rejected_ids,
                                      lambda_contrast=0.50 if armed else 0.40,
                                      margin=2.5 if armed else 2.0)
    first = cross_entropy(z[:1], y[:1])
    if len(y) == 1:
        return first + margin
    if query_start is not None and query_start > 1:
        q = query_start
        bridge = cross_entropy(z[1:q], y[1:q])
        query = cross_entropy(z[q:], y[q:])
        penalty = (bridge_digit_unlikelihood(z[1:q], digit_token_ids)
                   if digit_token_ids is not None else 0.0)
        return 0.25 * first + 0.25 * bridge + 1.00 * query + penalty + margin
    cont = cross_entropy(z[1:], y[1:])
    if target.strip() in ("<|stay_silent|>", "<|wait|>"):
        return (1.00 if armed else 0.75) * first + 0.25 * cont + margin
    if partition is not None and not target.lstrip().startswith("<|"):
        cont = 0.15 * cont + 0.85 * _stage2_remainder_kl(logits[:, 1:], *(p[:, 1:] for p in partition))
    return 0.50 * first + 0.50 * cont + margin


def _stage2_groups(projector, lora_params, action_params, lr, freeze_projector=True):
    projector.requires_grad_(not freeze_projector)
    projector.train(not freeze_projector)
    groups = [
        {"params": lora_params, "lr": lr, "weight_decay": 0.05},
        _stage2_action_group(action_params, lr),
    ]
    if not freeze_projector:
        groups.append({"params": list(projector.parameters()), "lr": lr * 0.2, "weight_decay": 0.05})
    return groups


def _projector_drift(projector, reference, frozen):
    import torch

    with torch.no_grad():
        delta = torch.cat([(v.float() - reference[k].float()).flatten()
                           for k, v in projector.state_dict().items()])
        maximum = delta.abs().max().item()
        if frozen and maximum != 0:
            raise AssertionError(f"Frozen EarBridge changed by {maximum}")
        return {"frozen": frozen, "max_abs_diff": maximum, "l2": delta.norm().item()}


def _stage2_use_teacher(rec, target_text, *, use_replay, replay_system):
    conversational = use_replay and replay_system == SYSTEM_TRACK_B_AUDIO_NATIVE
    transcript = rec.get("teacher_transcript") or rec.get("transcript") or ""
    return (
        (conversational or bool(rec.get("teacher_kl")))
        and not target_text.lstrip().startswith("<|")
        and bool(transcript.strip())
    )


def _stage2_teacher_history(rec):
    """Never feed untrained control embeddings or the arming instruction to the teacher."""
    if rec.get("regime") in ("wake", "conditional_silence_and_wake_cue"):
        return None
    return [
        turn for turn in rec.get("history") or ()
        if "<|stay_silent|>" not in str(turn) and "<|delegate|>" not in str(turn)
    ]


def _stage2_teacher_partition(teacher_logits):
    # Retain absolute mass. Renormalizing on the top entries discards the tail.
    p_top, indices = teacher_logits.float().softmax(-1).topk(64, dim=-1)
    p_rest = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(1e-6, 1.0)
    return p_top, indices, p_rest


def _stage2_remainder_kl(logits, p_top, indices, p_rest):
    """KL on the teacher's 64 tokens and their complement, averaged over positions."""
    q_log_top = logits.float().log_softmax(-1).gather(-1, indices)
    q_rest = (1.0 - q_log_top.exp().sum(dim=-1, keepdim=True)).clamp(1e-6, 1.0)
    top = (p_top * (p_top.clamp_min(1e-12).log() - q_log_top)).sum(dim=-1)
    rest = (p_rest * (p_rest.log() - q_rest.log())).squeeze(-1)
    return (top + rest).mean()


def _stage2_loss(ce_loss, *, kl=None, rejected_ce=None):
    loss = ce_loss if kl is None else 0.35 * ce_loss + 0.65 * kl
    if rejected_ce is not None:
        loss = loss + (contrastive_target_loss(ce_loss, rejected_ce) - ce_loss)
    return loss


def _stage2_teacher_topk(core, wrapped_names, tokenizer, rec, target_ids):
    """Score text history and the clean transcript with every adapter disabled."""
    import torch

    adapters = [core.get_submodule(name) for name in wrapped_names]
    rows = [core.get_input_embeddings(), core.lm_head]
    scales = [layer.scaling for layer in adapters]
    enabled = [layer.enabled for layer in rows]
    training = core.training
    try:
        core.eval()
        with torch.no_grad():
            for layer in adapters:
                layer.scaling = 0.0
            for layer in rows:
                layer.enabled = False
            prefix, suffix = _apply_chat_prefix_suffix(
                tokenizer, STAGE15_QA_SYSTEM, history=_stage2_teacher_history(rec),
            )
            transcript = rec.get("teacher_transcript") or rec["transcript"]
            ids = tokenizer.encode(prefix + transcript.strip() + suffix, add_special_tokens=False)
            prompt = target_ids.new_tensor([ids])
            teacher = rows[0](torch.cat([prompt, target_ids[:, :-1]], dim=1))
            logits = core(inputs_embeds=teacher, use_cache=False, logits_to_keep=target_ids.size(1)).logits
            return _stage2_teacher_partition(logits)
    finally:
        for layer, scale in zip(adapters, scales):
            layer.scaling = scale
        for layer, active in zip(rows, enabled):
            layer.enabled = active
        core.train(training)


def _wrap_stage2_lora(core, lora_rank, lora_dropout, lora_targets="full_attn"):
    import torch
    from torch import nn

    if lora_targets not in ("full_attn", "all"):
        raise ValueError("Unknown LoRA target scope")
    target_suffixes = tuple(f"self_attn.{k}_proj" for k in "qkvo")
    if lora_targets == "all":
        target_suffixes += ("linear_attn.out_proj",)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, alpha: float = 1.0, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.scaling = alpha
            self.dropout = float(dropout)
            self.lora_A = nn.Parameter(
                torch.randn(base.in_features, rank, device=base.weight.device, dtype=base.weight.dtype)
                * (1.0 / math.sqrt(base.in_features))
            )
            self.lora_B = nn.Parameter(
                torch.zeros(rank, base.out_features, device=base.weight.device, dtype=base.weight.dtype)
            )

        def forward(self, x):
            z = nn.functional.dropout(x, p=self.dropout, training=self.training) if self.dropout > 0.0 else x
            return self.base(x) + ((z @ self.lora_A) @ self.lora_B) * self.scaling

    wrapped_names: list[str] = []
    for mod_name, module in list(core.named_modules()):
        if not mod_name.endswith(target_suffixes) or not isinstance(module, nn.Linear):
            continue
        parent_path, child_name = mod_name.rsplit(".", 1)
        parent = core.get_submodule(parent_path)
        setattr(parent, child_name, LoRALinear(module, lora_rank, alpha=1.0, dropout=lora_dropout))
        wrapped_names.append(mod_name)
    if not wrapped_names:
        raise RuntimeError("No Qwen3.6 target linear layers matched for Stage 2 LoRA")
    return wrapped_names


_SMALL_NUMBERS = {name: n for n, name in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split()
)}
_TENS = {name: n * 10 for n, name in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2
)}
_NUMBER_WORDS = set(_SMALL_NUMBERS) | set(_TENS) | {"hundred", "thousand"}


def _grpo_numbers(text):
    """Ordered bare numeric values. Only consume 'and' inside a scaled cardinal."""
    words = re.findall(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[a-z]+|[^\w\s-]", text.lower())
    words.extend([""] * 4)

    def below_hundred(i):
        word = words[i]
        if word in _TENS:
            unit = _SMALL_NUMBERS.get(words[i + 1], 0)
            if 0 < unit < 10:
                return _TENS[word] + unit, i + 2
            return _TENS[word], i + 1
        if word in _SMALL_NUMBERS:
            return _SMALL_NUMBERS[word], i + 1
        return 0, i

    def below_thousand(i):
        n, j = below_hundred(i)
        if 0 < n < 10 and words[j] == "hundred":
            j += 1
            k = j + (words[j] == "and")
            part, end = below_hundred(k)
            return 100 * n + part, end if end > k else j
        return n, j

    result = []
    i = 0
    while i < len(words) - 4:
        word = words[i]
        if word[0].isdigit():
            result.append(word.replace(",", ""))
            i += 1
            continue
        n, end = below_thousand(i)
        if end == i:
            i += 1
            continue
        if n and words[end] == "thousand":
            end += 1
            k = end + (words[end] == "and")
            part, j = below_thousand(k)
            n = n * 1000 + part
            if j > k:
                end = j
        value = str(n)
        if words[end] == "point" and _SMALL_NUMBERS.get(words[end + 1], 10) < 10:
            end += 1
            value += "."
            while _SMALL_NUMBERS.get(words[end], 10) < 10:
                value += str(_SMALL_NUMBERS[words[end]])
                end += 1
        result.append(value)
        i = end
    return result


def _ordered_matches(predicted, reference):
    """Length of the longest common subsequence, preserving duplicate operands."""
    row = [0] * (len(reference) + 1)
    for number in predicted:
        prev, row = row, [0]
        for j, expected in enumerate(reference):
            row.append(prev[j] + 1 if number == expected else max(prev[j + 1], row[-1]))
    return row[-1]


def grpo_reward(record, completion, *, ended):
    """Offline training supervision only. Completion excludes the terminal EOS."""
    target = record["thinker_target"].strip()
    if target in ("<|wait|>", "<|stay_silent|>"):
        if ended and completion == target:
            return 1.8
        return -1.0 if target == "<|stay_silent|>" and record.get("history_audio_turns") else -0.6
    text = completion.strip()
    if target.startswith("<|delegate|>"):
        if not text.startswith("<|delegate|>") or text.count("||") != 1:
            return -0.5
        bridge, query = text.removeprefix("<|delegate|>").split("||")
        if not bridge.strip() or not query.strip() or "<|" in bridge + query:
            return -0.5
        if _grpo_numbers(bridge):
            return -0.5
        pred, ref = _grpo_numbers(query), _grpo_numbers(record["transcript"])
        if pred == ref:
            return 2.0
        matched = _ordered_matches(pred, ref)
        return round(0.2 + 1.2 * matched / max(len(pred), len(ref)), 6) if matched else -0.2
    if not text or "<|" in text or "||" in text:
        return -0.5
    gold = str(record.get("expected_answer") or record.get("answer") or target)
    correct = score_spoken_qa_row(dict(record, expected_answer=gold), text)["correct"]
    correct |= _normalize_words(text) == _normalize_words(gold)
    return 2.0 if correct else 0.2


def grpo_advantages(rewards):
    rewards = rewards.float()
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4) if rewards.min() != rewards.max() else rewards * 0


def _validate_lora_scope(names, scope):
    expected = {f"self_attn.{k}_proj": 10 for k in "qkvo"}
    if scope == "all":
        expected["linear_attn.out_proj"] = 30
    if scope not in ("full_attn", "all") or len(set(names)) != len(names) or len(names) != sum(expected.values()):
        raise ValueError("Invalid LoRA module count or scope")
    parents = {}
    for suffix, count in expected.items():
        layers = {n.removesuffix("." + suffix) for n in names if n.endswith("." + suffix)}
        if len(layers) != count:
            raise ValueError(f"Invalid projection coverage for {suffix}")
        parents[suffix] = layers
    full = parents["self_attn.q_proj"]
    if any(parents[f"self_attn.{k}_proj"] != full for k in "kvo") or full & parents.get("linear_attn.out_proj", set()):
        raise ValueError("Inconsistent attention layers")


def _grpo_scope(init, *, freeze_projector, requested=None):
    names = init["wrapped_modules"]
    scope = init.get("lora_targets") or ("all" if len(names) == 70 else "full_attn")
    if not freeze_projector or (requested is not None and requested != scope):
        raise ValueError("GRPO requires frozen projector and matching LoRA scope")
    _validate_lora_scope(names, scope)
    expected = {f"{n}.lora_{ab}" for n in names for ab in "AB"}
    if set(init["lora_state_dict"]) != expected:
        raise ValueError("Incomplete or unexpected LoRA tensors")
    return scope


def _counterfactual_pairs(records):
    """Validate twins before sampling. The two families have independent key spaces."""
    groups = {}
    families = {"armed_question": "armed", "wake": "armed",
                "mid_utterance_wait": "pair", "full": "pair"}
    for r in records:
        kind = r.get("regime")
        if kind not in families:
            continue
        family = families[kind]
        key = (r.get("history_pair") if family == "armed" else
               r.get("pair_id") or r.get("origin_episode"))
        if not key:
            raise ValueError(f"Missing twin key for {kind}")
        group = groups.setdefault((family, key), {})
        if kind in group:
            raise ValueError(f"Duplicate twin {key}")
        group[kind] = r
    pairs = {"armed": [], "pair": []}
    for (family, key), group in groups.items():
        left, right = ("armed_question", "wake") if family == "armed" else ("mid_utterance_wait", "full")
        if set(group) != {left, right}:
            raise ValueError(f"Incomplete twins {key}")
        a, b = group[left], group[right]
        control = "<|stay_silent|>" if family == "armed" else "<|wait|>"
        if a["thinker_target"] != control or not b["thinker_target"].strip() or b["thinker_target"].lstrip().startswith("<|"):
            raise ValueError(f"Invalid twin targets {key}")
        if family == "armed":
            h = a.get("history_audio_turns")
            if not h or h != b.get("history_audio_turns") or any(a.get(k) != b.get(k) for k in ("provider", "voice_id")):
                raise ValueError(f"Mismatched armed history or speaker {key}")
        else:
            if (not a.get("ch0_user_wav") or any(a.get(k) != b.get(k) for k in
                    ("ch0_user_wav", "user_start_ms", "user_end_ms", "origin_episode"))
                    or not 0 < a.get("crop_ratio", 1) < 1 or b.get("crop_ratio", 1) != 1):
                raise ValueError(f"Mismatched crop/full source {key}")
        pairs[family].append((a, b))
    if not all(pairs.values()):
        raise ValueError("Both armed and wait twins required")
    return pairs


def _sft_pools(records):
    families = _counterfactual_pairs(records)
    all_pairs = families["armed"] + families["pair"]
    paired = {id(x) for twin in all_pairs for x in twin}
    others = [r for r in records if id(r) not in paired]
    if not others:
        raise ValueError("Missing independent duplex microbatches")
    return all_pairs, others


def validate_duplex_partition(training, validation, *, digest, canonical, entity):
    """Audit records including replay, inherited speakers and audio history."""
    def inventory(rows):
        keys = {k: set() for k in ("audio", "prompt", "cue", "entity", "voice", "session")}
        for r in rows:
            paths = [r.get("ch0_user_wav") or r.get("audio_wav")]
            paths.extend(h["user_wav"] for h in r.get("history_audio_turns", ()))
            for path in paths:
                if not path or "qwen" in str(path).lower() or "qwen" in r.get("source", "").lower():
                    raise ValueError("Missing or self-synthesized audio")
                keys["audio"].add(digest(path))
            if r.get("cue"):
                keys["cue"].add(canonical(r["cue"]))
            for field in ("transcript", "teacher_transcript", "spoken_input"):
                if r.get(field):
                    keys["prompt"].add(canonical(r[field]))
            if r.get("category") == "uk_entity" and not r["thinker_target"].startswith("<|"):
                keys["entity"].add(entity(r.get("answer") or r.get("expected_answer") or r["thinker_target"]))
            for voice in (r.get("voice_id"), r.get("mic_voice")):
                if voice:
                    keys["voice"].add(voice)
            if r.get("session_id"):
                keys["session"].add(r["session_id"])
        return keys

    train, held = inventory(training), inventory(validation)
    overlap = {k: len(train[k] & held[k]) for k in train}
    if any(overlap.values()):
        raise ValueError(f"Training/validation contamination: {overlap}")
    return overlap


def _sft_twin_schedule(records, rng, steps, *, grad_accum=4, replay_ratio=0.25,
                       world_size=1, rank=0):
    """Yield duplex rows first. Remaining microbatches are reserved for replay."""
    if grad_accum < 4 or not 0 <= rank < world_size:
        raise ValueError("Invalid twin accumulation or rank")
    if not 0 <= replay_ratio <= (grad_accum - 3) / grad_accum:
        raise ValueError("Replay must leave room for two twins and a single")
    pairs, singles = _sft_pools(records)

    def shard(pool, seed):
        # Stride the concatenation of shuffled epochs. Rotating the first
        # rank avoids dropped tails and padding when N % world_size != 0.
        import random
        stream = random.Random(seed)
        offset = rank
        while True:
            epoch = stream.sample(pool, len(pool))
            yield from epoch[offset::world_size]
            offset = (offset - len(pool)) % world_size

    twins = shard(pairs, rng.getrandbits(64))
    independent = shard(singles, rng.getrandbits(64))
    previous = 0
    for step in range(1, steps + 1):
        cumulative = round(step * grad_accum * replay_ratio)
        n = grad_accum - 2 - (cumulative - previous)
        previous = cumulative
        yield (*next(twins), *(next(independent) for _ in range(n)))


def _hard_armed(record):
    """Training-only stratification. Never used in generation or evaluation."""
    return bool(
        record.get("hard_armed")
        or record.get("category") in ("general_qa", "uk_entity")
        or len(record.get("history_audio_turns") or ()) == 1
        or re.search(r"^\s*(?:quick question|briefly|just checking|actually|tell me|one quick thing|by the way)\b"
                     r"|\b(?:booking[ -](?:code|reference)|post[ -]?code)\b",
                     record.get("transcript") or "", re.I)
    )


def _grpo_schedule(records, rng, steps):
    pairs = _counterfactual_pairs(records)
    pools = {k: [(r,) for r in records if r.get("grpo_stratum") == k] for k in ("direct", "hard")}
    hard_armed = [pair for pair in pairs["armed"] if _hard_armed(pair[0])]
    pools.update(armed=hard_armed or pairs["armed"], wake=pairs["armed"], pair=pairs["pair"])
    if not all(pools.values()):
        raise ValueError("Expected all five audio GRPO strata")
    order = list(pools)
    for i in range(steps):
        if i % len(order) == 0:
            rng.shuffle(order)
        key = order[i % len(order)]
        yield key, rng.choice(pools[key])


def _rescue_anchor(rewards, teacher_forced_ce):
    """Only evaluate the extra forward on groups with no positive reward."""
    return 0.25 * teacher_forced_ce() if max(rewards) <= 0 else 0.0


_GRPO_MAX_NEW_TOKENS = 80


def _grpo_objective(logits, reference, sampled, ids, mask, advantages, temperature, kl_weight):
    """Clipped token ratios on the sampled nucleus and exact full-vocabulary forward KL."""
    import torch

    logp = logits.float().log_softmax(-1)
    ref = reference.float().log_softmax(-1)
    kl = (logp.exp() * (logp - ref)).sum(-1)
    def selected(x):
        return x.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    support = sampled.isfinite()
    current = (logits.float() / temperature).masked_fill(~support, -torch.inf)
    diff = (selected(current) - selected(sampled.float())).masked_fill(~mask, 0)
    ratio = diff.exp()
    a = advantages[:, None]
    gain = torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
    def average(x):
        return ((x * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
    return average(kl_weight * kl - gain), average(kl.detach())


def run_torch_stage2_duplex_grpo_loop(
    config, records, *, stage1_checkpoint, stage2_bundle, encoder_path, thinker_path,
    out_dir, group_size=6, temperature=0.7, kl_weight=0.05, freeze_projector=True, lora_targets=None,
    candidate_every=40,
):
    """One on-policy update per singleton or twin pair, sharing frozen weights with an immutable SFT reference."""
    import random
    import torch

    if group_size < 2 or temperature <= 0 or kl_weight < 0 or candidate_every < 1:
        raise ValueError("Invalid GRPO parameters")
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    init = torch.load(stage2_bundle, map_location="cpu", weights_only=True)
    scope = _grpo_scope(init, freeze_projector=freeze_projector, requested=lora_targets)
    stage1 = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
    pinned = stage1.get("state_dict") or stage1["projector_state_dict"]
    proj_cfg = ProjectorConfig(encoder_id=config.encoder_id, thinker_id=config.thinker_id,
                               downsample_factor=config.downsample_factor, hidden_dim=config.hidden_dim,
                               projector_act=config.projector_act)
    projector = build_torch_audio_projector(proj_cfg).to(device).eval().requires_grad_(False)
    projector.load_state_dict(init["projector_state_dict"])
    before = _projector_drift(projector, pinned, True)
    ear, encode = _load_portable_ear(config.encoder_id, encoder_path, device)
    ear.eval().requires_grad_(False)
    core, tok, meta = _load_frozen_qwen_text_core(thinker_path, device)
    core.requires_grad_(False)
    embed, head = install_action_rows(core, tok)
    for name, layer in (("embed_tokens", embed), ("lm_head", head)):
        layer.restore(init["action_rows"][name].to(device))
    names = _wrap_stage2_lora(core, init["lora_rank"], 0.0, scope)
    if len(names) not in (40, 70) or set(names) != set(init["wrapped_modules"]):
        raise ValueError("GRPO and SFT module sets differ")
    params = {k: p for k, p in core.named_parameters() if p.requires_grad}
    lora = {k: p for k, p in params.items() if ".lora_" in k}
    assert set(lora) == set(init["lora_state_dict"]) and len(lora) == 2 * len(names)
    assert {id(p) for p in params.values()} == {id(p) for p in [*lora.values(), embed.action_delta, head.action_delta]}
    with torch.no_grad():
        for k, p in lora.items():
            p.copy_(init["lora_state_dict"][k])
    core.eval()  # deterministic scoring, gradients stay enabled
    frozen = {k: p.detach().clone() for k, p in params.items()}
    ref_delta = next(frozen[k] for k, p in params.items() if p is embed.action_delta)
    optimizer = torch.optim.AdamW(params.values(), lr=config.learning_rate, weight_decay=0.01)
    eos = meta["eos_token_ids"]
    k = config.downsample_factor
    trace = []

    def embed_both(ids):
        ref = torch.func.functional_call(embed, {"action_delta": ref_delta}, (ids,))
        return torch.cat([embed(ids), ref.detach()], dim=0)

    def audio_both(features):
        return projector(features).expand(2, -1, -1)

    audio_both.training = False

    def rollout(prompt, sample):
        count = group_size if sample else 1
        inputs = prompt.detach().repeat(count, 1, 1)
        opts = dict(temperature=temperature, top_p=0.95, top_k=0) if sample else {}
        return core.generate(inputs_embeds=inputs, attention_mask=torch.ones(inputs.shape[:2], device=device, dtype=torch.long),
                             do_sample=sample, max_new_tokens=_GRPO_MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=eos[0],
                             return_dict_in_generate=True, output_scores=True, use_cache=True, **opts)

    def save(path, step):
        _projector_drift(projector, pinned, True)
        torch.save({**init, "lora_state_dict": {n: p.detach().cpu() for n, p in lora.items()},
                    "action_rows": effective_action_rows(core), "steps_completed": step,
                    "lora_dropout": 0.0, "lora_targets": scope, "stage": "duplex-grpo"}, path)

    def accumulate(rec, divisor):
        wave = _causal_crop_and_resample(rec, echo_augmentation=False)[-320000:]
        with torch.no_grad():
            audio = audio_both(encode(wave, downsample_k=k)).to(torch.bfloat16)
        # Batch element 1 uses the original action embeddings for the SFT reference.
        prompt, ref_prompt = _assemble_audio_history_prompt_embeds(
            tok, embed_both, SYSTEM_TRACK_B_AUDIO_NATIVE, rec.get("history_audio_turns") or [],
            audio, encode, audio_both, k, device,
        ).split(1)
        with torch.no_grad():
            generated = rollout(prompt, True)
            sampled = torch.stack(generated.scores, 1)
            ids = generated.sequences[:, -sampled.size(1):]
            del generated
            def grade(seq):
                stop = next((i for i, v in enumerate(seq) if v in eos), len(seq))
                text = tok.decode(seq[:stop], skip_special_tokens=False)
                return grpo_reward(rec, text, ended=stop < len(seq))
            outputs = ids.tolist()
            rewards = [grade(seq) for seq in outputs]
            greedy = None
            if len(set(rewards)) == 1:
                greedy = grade(rollout(prompt, False).sequences[0].tolist())
            advantages = grpo_advantages(torch.tensor(rewards, device=device))
            end = torch.isin(ids, ids.new_tensor(eos)).long()
            mask = (end.cumsum(1) - end) == 0
            ref_inputs = torch.func.functional_call(embed, {"action_delta": ref_delta}, (ids[:, :-1],))
            ref_x = torch.cat((ref_prompt.expand(group_size, -1, -1), ref_inputs), 1)
            ref = torch.func.functional_call(core, frozen, (), dict(inputs_embeds=ref_x,
                                             use_cache=False, logits_to_keep=ids.size(1))).logits
        x = torch.cat((prompt.expand(group_size, -1, -1), embed(ids[:, :-1])), 1)
        logits = core(inputs_embeds=x, use_cache=False, logits_to_keep=ids.size(1)).logits
        loss, kl = _grpo_objective(logits, ref, sampled, ids, mask, advantages, temperature, kl_weight)
        def target_ce():
            target = tok.encode(rec["thinker_target"], add_special_tokens=False) + [eos[0]]
            y = ids.new_tensor([target])
            inputs = torch.cat((prompt, embed(y[:, :-1])), dim=1)
            scores = core(inputs_embeds=inputs, use_cache=False, logits_to_keep=len(target)).logits
            return torch.nn.functional.cross_entropy(scores[0].float(), y[0])

        anchor = _rescue_anchor(rewards, target_ce)
        loss = loss + anchor
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite GRPO loss")
        (loss / divisor).backward()
        return dict(episode=rec["episode_id"], regime=rec["regime"], rewards=rewards,
                    greedy_reward=greedy, loss=loss.item(), kl=kl.item(),
                    rescued=max(rewards) <= 0, completions=outputs)

    schedule = _grpo_schedule(records, random.Random(config.seed), config.steps)
    for step, (stratum, group) in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        prompts = [accumulate(rec, len(group)) for rec in group]
        torch.nn.utils.clip_grad_norm_(params.values(), config.grad_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        trace.append(dict(step=step, stratum=stratum, prompts=prompts))
        if step == 1 or step % 10 == 0:
            print(step, stratum, [x["rewards"] for x in prompts], flush=True)

        if step % candidate_every == 0 and os.getenv("DUPLEX_SAVE_VALIDATION_CANDIDATES") == "1":
            save(out_dir / f"candidate_{step:04d}.pt", step)
    path = out_dir / "stage2_duplex_grpo.pt"
    save(path, config.steps)
    receipt = dict(stage="duplex-grpo", config=asdict(config), sft_sha256=_sha256_file(stage2_bundle),
                   bundle_sha256=_sha256_file(path), group_size=group_size, temperature=temperature,
                   kl_weight=kl_weight, wrapped_modules=names, initial_drift=before, lora_targets=scope,
                   max_new_tokens=_GRPO_MAX_NEW_TOKENS, anchor_weight=0.25,
                   projector_drift=_projector_drift(projector, pinned, True), trace=trace)
    (out_dir / "stage2_duplex_grpo_receipt.json").write_text(json.dumps(receipt) + "\n")
    return receipt


def _restore_stage2_init(init, core, embed_layer, output_layer, projector, wrapped_names,
                         *, freeze_projector, lora_rank, lora_targets):
    """Validate against the already loaded Stage 1.5 projector, then restore adapters only."""
    import torch

    _grpo_scope(init, freeze_projector=freeze_projector, requested=lora_targets)
    if init["lora_rank"] != lora_rank or set(init["wrapped_modules"]) != set(wrapped_names):
        raise ValueError("Warm-start rank or module mismatch")
    reference = init["projector_state_dict"]
    state = projector.state_dict()
    if state.keys() != reference.keys() or any(state[k].shape != reference[k].shape for k in state):
        raise ValueError("Warm-start projector mismatch")
    _projector_drift(projector, {k: v.to(state[k].device) for k, v in reference.items()}, True)
    params = {n: p for n, p in core.named_parameters() if ".lora_" in n}
    weights = init["lora_state_dict"]
    if params.keys() != weights.keys() or any(p.shape != weights[n].shape for n, p in params.items()):
        raise ValueError("Warm-start LoRA tensor mismatch")
    layers = {"embed_tokens": embed_layer, "lm_head": output_layer}
    rows = init["action_rows"]
    if any(rows[n].shape != layer.action_delta.shape for n, layer in layers.items()):
        raise ValueError("Warm-start action row mismatch")
    with torch.no_grad():
        for n, layer in layers.items():
            layer.restore(rows[n].to(layer.action_delta.device))
        for n, p in params.items():
            p.copy_(weights[n])


def run_torch_stage2_duplex_lora_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    stage1_checkpoint: Path,
    out_dir: Path,
    encoder_path: Path,
    thinker_path: Path,
    eval_records: list[dict] | None = None,
    replay_records: list[dict] | None = None,
    replay_ratio: float = 0.25,
    lora_rank: int = 32,
    lora_dropout: float = 0.05,
    grad_accum: int = 4,
    save_every_steps: int = 200,
    eval_every_steps: int = 25,
    eval_samples: int = 12,
    lora_targets: str = "full_attn",
    freeze_projector: bool = True,
    init_stage2_bundle: Path | None = None,
) -> dict:
    """Adapt the Thinker LoRA and action rows, keeping the aligned EarBridge fixed by default."""
    _check_stage2_foils(records)
    _check_stage2_foils(replay_records or [])
    import random
    import time
    import torch
    import torch.distributed as dist
    import torch.nn as nn

    if not records:
        raise ValueError("Expected non-empty duplex records for Stage 2 LoRA training")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_dist = world_size > 1
    if use_dist and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    is_main = rank == 0
    out_dir = Path(out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if use_dist:
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        # Pre-warm NCCL comm buffers while VRAM is free (avoids ncclCuMemAlloc OOM after 70GB model load).
        _warm = torch.zeros(1, device=device)
        dist.all_reduce(_warm, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        del _warm
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(config.seed)
    rng = random.Random(config.seed + rank * 10007)

    try:
        proj_cfg = ProjectorConfig(
            encoder_id=config.encoder_id,
            thinker_id=config.thinker_id,
            downsample_factor=config.downsample_factor,
            hidden_dim=config.hidden_dim,
            projector_act=config.projector_act,
        )
        binding = projector_binding_receipt(proj_cfg)
        projector = build_torch_audio_projector(proj_cfg).to(device)
        ckpt = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
        initial_projector = ckpt.get("state_dict") or ckpt["projector_state_dict"]
        projector.load_state_dict(initial_projector)

        ear_encoder, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device)
        if use_dist:
            for r in range(world_size):
                if rank == r:
                    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
                    torch.cuda.empty_cache()
                dist.barrier()
        else:
            core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
        core.train()
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        embed_layer, output_layer = install_action_rows(core, tokenizer)
        action_params = [embed_layer.action_delta, output_layer.action_delta]

        wrapped_names = _wrap_stage2_lora(core, lora_rank, lora_dropout, lora_targets)
        _validate_lora_scope(wrapped_names, lora_targets)
        init_sha = None
        if init_stage2_bundle is not None:
            init_sha = _sha256_file(init_stage2_bundle)
            _restore_stage2_init(
                torch.load(init_stage2_bundle, map_location="cpu", weights_only=True),
                core, embed_layer, output_layer, projector, wrapped_names,
                freeze_projector=freeze_projector, lora_rank=lora_rank, lora_targets=lora_targets,
            )

        lora_params = [p for n, p in core.named_parameters() if ".lora_" in n]
        for p in lora_params:
            p.requires_grad_(True)

        groups = _stage2_groups(projector, lora_params, action_params, config.learning_rate, freeze_projector)
        named_params = [
            *[(f"audio_encoder.{n}", p.requires_grad) for n, p in ear_encoder.named_parameters()],
            *[(f"audio_projector.{n}", p.requires_grad) for n, p in projector.named_parameters()],
            *[(n, p.requires_grad) for n, p in core.named_parameters()],
        ]
        freeze_report = verify_freeze_invariants(named_params, stage=2)

        def _make_prompt_embs(sys_text: str):
            p_txt, s_txt = _apply_chat_prefix_suffix(tokenizer, sys_text)
            p_ids = torch.tensor(tokenizer.encode(p_txt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            s_ids = torch.tensor(tokenizer.encode(s_txt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            return embed_layer(p_ids).to(torch.bfloat16), embed_layer(s_ids).to(torch.bfloat16)

        eos_str = tokenizer.eos_token or "<|im_end|>"
        train_recs = records[rank::world_size] if use_dist else list(records)
        if not train_recs:
            train_recs = list(records)
        replay_pool_src = replay_records[rank::world_size] if (replay_records and use_dist) else (list(replay_records) if replay_records else [])
        if replay_records and not replay_pool_src:
            replay_pool_src = list(replay_records)

        trainable = [p for group in groups for p in group["params"]]
        if use_dist:
            with torch.no_grad():
                for p in trainable:
                    dist.broadcast(p, src=0)
            torch.manual_seed(config.seed + rank)
        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps),
        )

        k = config.downsample_factor
        loss_history: list[float] = []
        eval_loss_history: list[dict] = []
        best_eval_loss = float("inf")
        best_eval_step: int | None = None
        best_bundle_path = out_dir / "best_stage2_duplex_lora.pt"
        pool: list[dict] = []
        replay_pool: list[dict] = []
        bundle_path = out_dir / "stage2_duplex_lora.pt"
        receipt_path = out_dir / "stage2_duplex_lora_receipt.json"
        t0 = time.monotonic()

        def _compute_eval_ce() -> float:
            eval_subset = eval_records or []
            if not eval_subset:
                return float("nan")
            projector.eval()
            core.eval()
            core.gradient_checkpointing_disable()
            total_val = 0.0
            count_val = 0
            with torch.no_grad():
                for rec in eval_subset:
                    target_text = str(rec.get("thinker_target") or (rec.get("talker_target") or {}).get("text") or "").strip()
                    if not target_text:
                        continue
                    wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
                    max_samples = 16_000 * 20
                    if len(wav_16k) > max_samples:
                        wav_16k = wav_16k[-max_samples:]
                    audio_embeds = projector(encode_wave_16k(wav_16k, downsample_k=k)).to(torch.bfloat16)
                    hist_audio = rec.get("history_audio_turns")
                    target_ids = torch.tensor(tokenizer.encode(target_text + eos_str, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
                    target_emb = embed_layer(target_ids).to(torch.bfloat16)
                    if hist_audio:
                        prompt_only = _assemble_audio_history_prompt_embeds(
                            tokenizer, embed_layer, SYSTEM_TRACK_B_AUDIO_NATIVE, hist_audio,
                            audio_embeds, encode_wave_16k, projector, k, device,
                        )
                        inputs_embeds = torch.cat([prompt_only, target_emb], dim=1)
                        ignore_len = prompt_only.shape[1]
                    else:
                        ep_emb, es_emb = _make_prompt_embs(SYSTEM_TRACK_B_AUDIO_NATIVE)
                        inputs_embeds = torch.cat([ep_emb, audio_embeds, es_emb, target_emb], dim=1)
                        ignore_len = ep_emb.shape[1] + audio_embeds.shape[1] + es_emb.shape[1]
                    labels = torch.cat([torch.full((1, ignore_len), -100, dtype=torch.long, device=device), target_ids], dim=1)
                    total_val += float(core(inputs_embeds=inputs_embeds, labels=labels, use_cache=False).loss.item())
                    count_val += 1
            projector.train(not freeze_projector)
            core.train()
            core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return total_val / float(max(1, count_val))

        def _save_bundle_file(path: Path, steps_done: int) -> None:
            lora_state = {n: p.detach().cpu() for n, p in core.named_parameters() if ".lora_" in n}
            torch.save({
                "projector_state_dict": projector.state_dict(),
                "lora_state_dict": lora_state,
                "action_rows": effective_action_rows(core),
                "wrapped_modules": wrapped_names,
                "lora_targets": lora_targets,
                "lora_rank": lora_rank,
                "lora_dropout": lora_dropout,
                "projector_binding": binding,
                "core_meta": core_meta,
                "steps_completed": steps_done,
            }, path)

        def _save_snapshot(steps_done: int, eval_results: list[dict]) -> dict:
            _save_bundle_file(bundle_path, steps_done)
            eos_rate = round(sum(1 for r in eval_results if r.get("stopped_on_eos")) / float(max(1, len(eval_results))), 4) if eval_results else None
            receipt = {
                "schema": "duplex-track-b-stage2-duplex-lora-receipt-v1",
                "mode": "torch_stage2_duplex_lora",
                "config": asdict(config),
                "core_meta": core_meta,
                "world_size": world_size,
                "grad_accum": grad_accum,
                "lora_rank": lora_rank,
                "lora_dropout": lora_dropout,
                "wrapped_modules_count": len(wrapped_names),
                "replay_ratio": replay_ratio if replay_records else 0.0,
                "stage1_checkpoint": str(stage1_checkpoint),
                "projector_binding": binding,
                "action_ids": list(TRACK_B_ACTION_TOKEN_IDS),
                "validation_rows": len(eval_records or []),
                "contrastive_examples_seen": contrast_count,
                "replay_examples_seen": replay_count,
                "teacher_kl_examples_seen": teacher_count,
                "teacher_and_contrastive_examples_seen": joint_count,
                "teacher_replay_examples_seen": teacher_replay_count,
                "teacher_partition": {"top_k": 64, "remainder": True, "continuation_kl": 0.85,
                                      "query_kl": 0.0, "system": STAGE15_QA_SYSTEM},
                "query_teacher_examples_seen": 0, "query_ce_examples_seen": query_count,
                "bridge_digit_token_count": 0 if digit_ids is None else digit_ids.numel(),
                "delegate_loss": {"first": 0.25, "bridge": 0.25, "query": 1.0, "digit": 0.25},
                "coupled_steps": coupled_steps,
                "total_duplex_utterances_global": (steps_done * grad_accum - replay_count) * world_size,
                "total_replay_utterances_global": replay_count * world_size,
                "epochs_completed_twins": steps_done * world_size / pair_count if twins else None,
                "epochs_completed_singles": (
                    ((grad_accum - 2) * steps_done - replay_count) * world_size / single_count
                    if twins else None
                ),
                "lora_targets": lora_targets,
                "projector_drift": _projector_drift(projector, initial_projector, freeze_projector),
                "freeze_invariants": freeze_report,
                "steps_completed": steps_done,
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "initial_loss": loss_history[0] if loss_history else None,
                "final_loss": loss_history[-1] if loss_history else None,
                "best_eval_step": best_eval_step,
                "best_eval_loss": round(best_eval_loss, 6) if best_eval_step is not None else None,
                "eval_loss_history": eval_loss_history,
                "eval_eos_rate": eos_rate,
                "loss_history": loss_history,
                "held_out_generations": eval_results,
                "stage2_bundle": str(bundle_path),
                "init_stage2_bundle": str(init_stage2_bundle) if init_stage2_bundle else None,
                "init_stage2_sha256": init_sha,
                "bundle_sha256": _sha256_file(bundle_path),
                "best_stage2_bundle": str(best_bundle_path) if best_bundle_path.is_file() else None,
                "best_bundle_sha256": _sha256_file(best_bundle_path) if best_bundle_path.is_file() else None,
            }
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            return receipt

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if is_main:
            print(
                f"[stage2-lora] starting encoder={config.encoder_id} k={k} world_size={world_size} "
                f"grad_accum={grad_accum} wrapped={len(wrapped_names)} rank={lora_rank} "
                f"steps={config.steps} lr={config.learning_rate} replay_ratio={replay_ratio if replay_records else 0.0} "
                f"duplex_total={len(records)} eval={len(eval_records) if eval_records else 0}",
                flush=True,
            )

        contrast_count = replay_count = teacher_count = query_count = 0
        digit_ids = None
        coupled_steps = {"armed": 0, "pair": 0}
        twins = None
        if any(r.get("history_pair") for r in records):
            if replay_ratio and not replay_pool_src:
                raise ValueError("Missing replay pool for coupled training")
            pair_count, single_count = map(len, _sft_pools(records))
            twins = _sft_twin_schedule(records, random.Random(config.seed), config.steps,
                                       grad_accum=grad_accum, replay_ratio=replay_ratio,
                                       world_size=world_size, rank=rank)
        joint_count = teacher_replay_count = 0
        for step in range(config.steps):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            coupled = next(twins) if twins is not None else None
            if coupled:
                coupled_steps["armed" if coupled[0]["regime"] == "armed_question" else "pair"] += 1
            for micro in range(grad_accum):
                use_replay = micro >= len(coupled) if coupled else bool(replay_pool_src) and (
                    (micro + step) % 2 == 0 if grad_accum % 2 == 0 and replay_ratio == 0.5 else
                    micro == step % 4 if grad_accum == 4 and replay_ratio == 0.25 else rng.random() < replay_ratio
                )
                replay_system = None
                if use_replay:
                    if not replay_pool:
                        replay_pool = list(replay_pool_src)
                        rng.shuffle(replay_pool)
                    rec = replay_pool.pop()
                    hist_audio = rec.get("history_audio_turns")
                    replay_count += 1
                    replay_system, target_text = _stage2_replay_target(rec)
                    p_emb, s_emb = _make_prompt_embs(replay_system)
                else:
                    if coupled:
                        rec = coupled[micro]
                    else:
                        if not pool:
                            pool = list(train_recs)
                            rng.shuffle(pool)
                        rec = pool.pop()
                    hist_audio = rec.get("history_audio_turns")
                    p_emb, s_emb = (None, None) if hist_audio else _make_prompt_embs(SYSTEM_TRACK_B_AUDIO_NATIVE)
                    target_text = str(rec.get("thinker_target") or (rec.get("talker_target") or {}).get("text") or "")

                step_seed = (step * grad_accum + micro) * world_size + rank
                wav_16k = _causal_crop_and_resample(
                    rec,
                    echo_augmentation=config.echo_augmentation,
                    impulse_seed=step_seed if step_seed % 3 == 0 else None,
                )
                max_samples = 16_000 * 20
                if len(wav_16k) > max_samples:
                    wav_16k = wav_16k[-max_samples:]
                audio_embeds = projector(encode_wave_16k(wav_16k, downsample_k=k)).to(torch.bfloat16)
                target_str = target_text + eos_str
                target_ids = torch.tensor(tokenizer.encode(target_str, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
                target_emb = embed_layer(target_ids).to(torch.bfloat16)
                if hist_audio:
                    prompt_only = _assemble_audio_history_prompt_embeds(
                        tokenizer, embed_layer, SYSTEM_TRACK_B_AUDIO_NATIVE, hist_audio,
                        audio_embeds, encode_wave_16k, projector, k, device,
                    )
                    inputs_embeds = torch.cat([prompt_only, target_emb], dim=1)
                    ignore_len = prompt_only.shape[1]
                else:
                    inputs_embeds = torch.cat([p_emb, audio_embeds, s_emb, target_emb], dim=1)
                    ignore_len = p_emb.shape[1] + audio_embeds.shape[1] + s_emb.shape[1]
                prompt = inputs_embeds[:, :ignore_len]
                positions = target_ids.size(1)
                q_start = None
                if target_text.lstrip().startswith("<|delegate|>"):
                    q_start = _delegate_query_start(tokenizer, target_ids)
                    query_count += int(q_start is not None)
                use_teacher = _stage2_use_teacher(
                    rec, target_text, use_replay=use_replay, replay_system=replay_system,
                )
                partition = None
                if use_teacher:
                    teacher_count += 1
                    teacher_replay_count += int(use_replay)
                    partition = _stage2_teacher_topk(core, wrapped_names, tokenizer, rec, target_ids)
                logits = core(inputs_embeds=inputs_embeds[:, :-1], use_cache=False,
                              logits_to_keep=positions).logits
                rejected_ids = [tokenizer.encode(f, add_special_tokens=False)[0] for f in _stage2_foils(rec)]
                if rejected_ids:
                    contrast_count += 1
                    joint_count += int(use_teacher)
                if q_start is not None and digit_ids is None:
                    digit_ids = _digit_token_ids(tokenizer, logits.size(-1), logits.device)
                loss = _position_loss(logits, target_ids, target_text, rejected_ids,
                                      armed_silence=(not use_replay and bool(hist_audio)
                                                     and target_text.strip() == "<|stay_silent|>"),
                                      partition=partition, query_start=q_start, digit_token_ids=digit_ids)
                del logits
                loss = loss / grad_accum
                loss.backward()
                step_loss += float(loss.item())

            if use_dist:
                if step == 0:
                    torch.cuda.empty_cache()
                for p in trainable:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(float(world_size))
                m_t = torch.tensor([step_loss], dtype=torch.float32, device=device)
                dist.all_reduce(m_t, op=dist.ReduceOp.SUM)
                step_loss = float((m_t / float(world_size)).item())

            torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            loss_history.append(round(step_loss, 6))

            step_num = step + 1
            if is_main and (step_num == 1 or step_num % 25 == 0 or step_num == config.steps):
                peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                print(
                    f"[stage2-lora] step {step_num}/{config.steps} loss={step_loss:.4f} "
                    f"lr={optimizer.param_groups[1]['lr']:.2e} peak_gb={peak_gb:.1f} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )
            if is_main and eval_records and eval_every_steps > 0 and (step_num == 1 or step_num % eval_every_steps == 0 or step_num == config.steps):
                val_ce = _compute_eval_ce()
                eval_loss_history.append({"step": step_num, "val_ce": round(val_ce, 6)})
                if step_num % eval_every_steps == 0 and os.getenv("DUPLEX_SAVE_VALIDATION_CANDIDATES") == "1":
                    _save_bundle_file(out_dir / f"candidate_{step_num:04d}.pt", step_num)
                improved = val_ce < best_eval_loss
                if improved:
                    best_eval_loss = val_ce
                    best_eval_step = step_num
                    _save_bundle_file(best_bundle_path, step_num)
                print(
                    f"[stage2-lora] eval step {step_num}/{config.steps} val_ce={val_ce:.4f} "
                    f"best={best_eval_loss:.4f}@{best_eval_step}{' *NEW_BEST*' if improved else ''}",
                    flush=True,
                )
            if is_main and save_every_steps > 0 and step_num % save_every_steps == 0 and step_num < config.steps:
                _save_snapshot(step_num, [])
            if use_dist:
                dist.barrier()

        _projector_drift(projector, initial_projector, freeze_projector)
        receipt: dict = {}
        if is_main:
            # Evaluate held-out generations from the best-val-CE checkpoint to avoid late memorization.
            if best_bundle_path.is_file():
                best_ckpt = torch.load(best_bundle_path, map_location=device, weights_only=True)
                projector.load_state_dict(best_ckpt["projector_state_dict"])
                embed_layer.restore(best_ckpt["action_rows"]["embed_tokens"])
                output_layer.restore(best_ckpt["action_rows"]["lm_head"])
                best_lora = best_ckpt.get("lora_state_dict") or {}
                for n, p in core.named_parameters():
                    if n in best_lora:
                        p.data.copy_(best_lora[n].to(device=p.device, dtype=p.dtype))
            projector.eval()
            core.eval()
            core.gradient_checkpointing_disable()
            eval_results: list[dict] = []
            eos_set = set(core_meta["eos_token_ids"])
            for i, rec in enumerate((eval_records or [])[:eval_samples]):
                with torch.no_grad():
                    wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
                    audio_embeds = projector(encode_wave_16k(wav_16k, downsample_k=k)).to(torch.bfloat16)
                    hist_audio = rec.get("history_audio_turns")
                    if hist_audio:
                        prompt_embeds = _assemble_audio_history_prompt_embeds(
                            tokenizer, embed_layer, SYSTEM_TRACK_B_AUDIO_NATIVE, hist_audio,
                            audio_embeds, encode_wave_16k, projector, k, device,
                        )
                    else:
                        ep_emb, es_emb = _make_prompt_embs(SYSTEM_TRACK_B_AUDIO_NATIVE)
                        prompt_embeds = torch.cat([ep_emb, audio_embeds, es_emb], dim=1)
                    attn_mask = torch.ones((1, prompt_embeds.shape[1]), dtype=torch.long, device=device)
                    gen_ids = core.generate(
                        inputs_embeds=prompt_embeds,
                        attention_mask=attn_mask,
                        max_new_tokens=64,
                        do_sample=False,
                        eos_token_id=core_meta["eos_token_ids"],
                    )
                out_toks = gen_ids[0].tolist()
                raw_gen = tokenizer.decode(gen_ids[0], skip_special_tokens=False)
                for _bt in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|pad|>"):
                    raw_gen = raw_gen.replace(_bt, "")
                eval_results.append({
                    "episode_id": rec.get("episode_id", f"eval-{i}"),
                    "source": rec.get("source"),
                    "regime": rec.get("regime"),
                    "expected": str(rec.get("thinker_target") or (rec.get("talker_target") or {}).get("text") or ""),
                    "generated": raw_gen.strip(),
                    "stopped_on_eos": any(tok in eos_set for tok in out_toks),
                })
            receipt = _save_snapshot(config.steps, eval_results)
            print(f"[stage2-lora] DONE steps={config.steps} final_loss={receipt['final_loss']} eval_eos_rate={receipt.get('eval_eos_rate')}", flush=True)
        if use_dist:
            dist.barrier()
        return receipt
    finally:
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()


def run_torch_stage3_talker_bridge_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    stage1_checkpoint: Path,
    out_dir: Path,
    encoder_path: Path,
    thinker_path: Path,
    talker_path: Path,
    bottleneck_dim: int = 256,
    grad_accum: int = 4,
    speaker_embed_path: Path | None = None,
) -> dict:
    """Train portable HiddenStateTalkerBridge (2048->256->2048) against Qwen3-TTS-12Hz-1.7B-Base talker projection."""
    import random
    import time
    from safetensors import safe_open
    import torch
    import torch.nn.functional as F

    if not records:
        raise ValueError("Expected non-empty records for Stage 3 talker-bridge training")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tts_cfg = json.loads((Path(talker_path) / "config.json").read_text(encoding="utf-8"))
    d_talker = int(tts_cfg["talker_config"]["hidden_size"])
    d_speaker = int(tts_cfg["speaker_encoder_config"]["enc_dim"])
    if d_talker != 2048 or d_speaker != 2048:
        raise ValueError(f"Unexpected Qwen3-TTS dims: d_talker={d_talker}, d_speaker={d_speaker}")

    # Load frozen Qwen3-TTS talker.text_projection weights directly from safetensors (no qwen_tts pkg needed).
    with safe_open(str(Path(talker_path) / "model.safetensors"), framework="pt", device="cpu") as sf:
        fc1_w = sf.get_tensor("talker.text_projection.linear_fc1.weight").to(device=device, dtype=torch.float32)
        fc1_b = sf.get_tensor("talker.text_projection.linear_fc1.bias").to(device=device, dtype=torch.float32)
        fc2_w = sf.get_tensor("talker.text_projection.linear_fc2.weight").to(device=device, dtype=torch.float32)
        fc2_b = sf.get_tensor("talker.text_projection.linear_fc2.bias").to(device=device, dtype=torch.float32)

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    projector = build_torch_audio_projector(proj_cfg).to(device)
    ckpt = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
    projector.load_state_dict(ckpt.get("state_dict") or ckpt["projector_state_dict"])
    projector.eval()
    for p in projector.parameters():
        p.requires_grad_(False)

    _, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device)
    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
    embed_layer = core.get_input_embeddings()
    d_thinker = int(embed_layer.weight.shape[-1])

    bridge = build_hidden_state_talker_bridge(d_thinker=d_thinker, bottleneck_dim=bottleneck_dim, d_talker=d_talker).to(device)
    bridge.train()

    spk_embed = None
    if speaker_embed_path is not None and Path(speaker_embed_path).is_file():
        raw_spk = torch.load(speaker_embed_path, map_location=device, weights_only=True)
        spk_embed = raw_spk.to(device=device, dtype=torch.float32).reshape(1, 1, d_speaker)

    prefix_text, suffix_text = _apply_chat_prefix_suffix(tokenizer, "Respond naturally in British English.")
    prefix_ids = torch.tensor(tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    suffix_ids = torch.tensor(tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        prefix_emb = embed_layer(prefix_ids).to(torch.bfloat16)
        suffix_emb = embed_layer(suffix_ids).to(torch.bfloat16)

    optimizer = torch.optim.AdamW(bridge.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps),
    )

    k = config.downsample_factor
    loss_history: list[float] = []
    pool: list[dict] = []
    t0 = time.monotonic()

    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            if not pool:
                pool = list(records)
                rng.shuffle(pool)
            rec = pool.pop()
            wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
            target_text = str(rec.get("thinker_target") or (rec.get("talker_target") or {}).get("text") or _record_user_transcript(rec)).strip()
            if not target_text:
                continue
            target_ids = torch.tensor(tokenizer.encode(target_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                audio_embeds = projector(encode_wave_16k(wav_16k, downsample_k=k)).to(torch.bfloat16)
                target_emb = embed_layer(target_ids).to(torch.bfloat16)
                s_in = torch.cat([prefix_emb, audio_embeds, suffix_emb, target_emb], dim=1)
                out = core(inputs_embeds=s_in, output_hidden_states=True, use_cache=False)
                h_tgt = out.hidden_states[-1][:, -target_ids.shape[1] :, :].float()
                # Target talker hidden representation via frozen Qwen3-TTS text_projection MLP.
                t_mid = F.silu(F.linear(target_emb.float(), fc1_w, fc1_b))
                t_tgt = F.linear(t_mid, fc2_w, fc2_b)

            pred = bridge(h_tgt, speaker_embed=spk_embed)
            cos_loss = 1.0 - F.cosine_similarity(pred, t_tgt, dim=-1).mean()
            mse_loss = F.mse_loss(pred, F.layer_norm(t_tgt, (d_talker,)))
            loss = (0.5 * cos_loss + 0.5 * mse_loss) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(bridge.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        loss_history.append(round(step_loss, 6))
        step_num = step + 1
        if step_num == 1 or step_num % 25 == 0 or step_num == config.steps:
            print(f"[stage3-talker] step {step_num}/{config.steps} loss={step_loss:.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    ckpt_path = out_dir / "talker_bridge.pt"
    torch.save({
        "state_dict": bridge.state_dict(),
        "d_thinker": d_thinker,
        "bottleneck_dim": bottleneck_dim,
        "d_talker": d_talker,
        "d_speaker": d_speaker,
        "talker_path": str(talker_path),
        "stage1_checkpoint": str(stage1_checkpoint),
        "core_meta": core_meta,
    }, ckpt_path)
    receipt = {
        "schema": "duplex-track-b-stage3-talker-bridge-receipt-v1",
        "mode": "torch_stage3_talker_bridge",
        "d_thinker": d_thinker,
        "bottleneck_dim": bottleneck_dim,
        "d_talker": d_talker,
        "d_speaker": d_speaker,
        "params": sum(p.numel() for p in bridge.parameters()),
        "steps_completed": config.steps,
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "loss_history": loss_history,
        "talker_bridge_checkpoint": str(ckpt_path),
        "talker_bridge_sha256": _sha256_file(ckpt_path),
    }
    (out_dir / "stage3_talker_bridge_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def apply_stage2_lora_bundle(core, bundle: dict, device, *, alpha: float = 1.0) -> int:
    """Attach LoRALinear modules matching a saved Stage 2 bundle onto frozen Qwen3.6 core."""
    import torch.nn as nn

    if "action_rows" in bundle:
        copy_action_rows(core.get_input_embeddings().weight, bundle["action_rows"]["embed_tokens"])
        copy_action_rows(core.lm_head.weight, bundle["action_rows"]["lm_head"])
    lora_state = bundle.get("lora_state_dict") or {}
    wrapped = set(bundle.get("wrapped_modules") or [])
    rank = int(bundle.get("lora_rank", 16))
    if not wrapped or not lora_state:
        return 0

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, a_t, b_t, scaling: float = 1.0):
            super().__init__()
            self.base = base
            self.scaling = scaling
            self.register_buffer("lora_A", a_t.to(device=base.weight.device, dtype=base.weight.dtype))
            self.register_buffer("lora_B", b_t.to(device=base.weight.device, dtype=base.weight.dtype))

        def forward(self, x):
            out = self.base(x)
            delta = (x @ self.lora_A) @ self.lora_B
            return out + delta * self.scaling

    count = 0
    for mod_name in sorted(wrapped):
        a_key = f"{mod_name}.lora_A"
        b_key = f"{mod_name}.lora_B"
        if a_key not in lora_state or b_key not in lora_state:
            continue
        parent_path, child_name = mod_name.rsplit(".", 1)
        parent = core.get_submodule(parent_path)
        base = getattr(parent, child_name)
        setattr(parent, child_name, LoRALinear(base, lora_state[a_key], lora_state[b_key], scaling=alpha))
        count += 1
    _ = rank
    return count


def run_audio_grounding_screen(
    config: TrackBStage1Config,
    pairs: list[dict],
    *,
    checkpoint: Path,
    encoder_path: Path,
    thinker_path: Path,
    out_dir: Path,
    system_prompt: str = GROUNDING_TRANSCRIPTION,
    stage2_bundle: Path | None = None,
) -> dict:
    """Fast automated minimal-pair audio-grounding screen (Gold text, Clean audio, Swapped, Silence)."""
    import torch
    import torch.nn.functional as F

    if not pairs:
        raise ValueError("Expected non-empty minimal pairs for grounding screen")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    projector = build_torch_audio_projector(proj_cfg).to(device)
    load_ckpt_path = stage2_bundle if stage2_bundle is not None else checkpoint
    ckpt = torch.load(load_ckpt_path, map_location=device, weights_only=True)
    projector.load_state_dict(ckpt.get("state_dict") or ckpt["projector_state_dict"])
    projector.eval()

    _, encode_wave_16k = _load_portable_ear(config.encoder_id, encoder_path, device)
    core, tokenizer, core_meta = _load_frozen_qwen_text_core(thinker_path, device)
    if stage2_bundle is not None:
        if "action_rows" in ckpt:
            ensure_track_b_action_tokens(tokenizer, core.get_input_embeddings().weight.size(0))
        apply_stage2_lora_bundle(core, ckpt, device, alpha=1.0)
    embed_layer = core.get_input_embeddings()
    prefix_text, suffix_text = _apply_chat_prefix_suffix(tokenizer, system_prompt)
    prefix_ids = torch.tensor(tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    suffix_ids = torch.tensor(tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        prefix_emb = embed_layer(prefix_ids).to(torch.bfloat16)
        suffix_emb = embed_layer(suffix_ids).to(torch.bfloat16)

    def seq_logprob(prompt_emb, candidate: str) -> float:
        ids = torch.tensor(tokenizer.encode(candidate, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            cand_emb = embed_layer(ids).to(torch.bfloat16)
            full = torch.cat([prompt_emb, cand_emb], dim=1)
            logits = core(inputs_embeds=full, use_cache=False).logits
            pos = logits[:, prompt_emb.shape[1] - 1 : full.shape[1] - 1, :].float()
            lp = F.log_softmax(pos, dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            return float(lp.sum().item())

    def greedy_gen(prompt_emb) -> tuple[str, str]:
        attn_mask = torch.ones((1, prompt_emb.shape[1]), dtype=torch.long, device=device)
        with torch.no_grad():
            gen_ids = core.generate(
                inputs_embeds=prompt_emb,
                attention_mask=attn_mask,
                max_new_tokens=40,
                do_sample=False,
                eos_token_id=core_meta["eos_token_ids"],
            )
        return (tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip(),
                tokenizer.decode(gen_ids[0], skip_special_tokens=False).strip())

    def _has_entity(gen: str, entity: str) -> bool:
        if not entity:
            return False
        norm_gen = re.sub(r"[^a-z0-9]", "", gen.lower())
        norm_ent = re.sub(r"[^a-z0-9]", "", entity.lower())
        return bool(norm_ent and norm_ent in norm_gen)

    k = config.downsample_factor
    gold_ok = audio_ok = swapped_flip = silence_bias = entity_exact = 0
    rows = []
    for pair in pairs:
        ans_a, ans_b = str(pair["text_a"]), str(pair["text_b"])
        ent_a = str(pair.get("entity_a") or ans_a)
        ent_b = str(pair.get("entity_b") or ans_b)
        wav_a = _causal_crop_and_resample({"audio_wav": pair["wav_a"]}, echo_augmentation=False)
        wav_b = _causal_crop_and_resample({"audio_wav": pair["wav_b"]}, echo_augmentation=False)
        sil_a = np.zeros_like(wav_a)
        with torch.no_grad():
            g_a = torch.cat([prefix_emb, embed_layer(torch.tensor(tokenizer.encode(ans_a, add_special_tokens=False), device=device).unsqueeze(0)).to(torch.bfloat16), suffix_emb], dim=1)
            g_b = torch.cat([prefix_emb, embed_layer(torch.tensor(tokenizer.encode(ans_b, add_special_tokens=False), device=device).unsqueeze(0)).to(torch.bfloat16), suffix_emb], dim=1)
            p_a = torch.cat([prefix_emb, projector(encode_wave_16k(wav_a, downsample_k=k)).to(torch.bfloat16), suffix_emb], dim=1)
            p_b = torch.cat([prefix_emb, projector(encode_wave_16k(wav_b, downsample_k=k)).to(torch.bfloat16), suffix_emb], dim=1)
            p_s = torch.cat([prefix_emb, projector(encode_wave_16k(sil_a, downsample_k=k)).to(torch.bfloat16), suffix_emb], dim=1)
        dg_a = seq_logprob(g_a, ans_a) - seq_logprob(g_a, ans_b)
        dg_b = seq_logprob(g_b, ans_a) - seq_logprob(g_b, ans_b)
        da = seq_logprob(p_a, ans_a) - seq_logprob(p_a, ans_b)
        db = seq_logprob(p_b, ans_a) - seq_logprob(p_b, ans_b)
        ds = seq_logprob(p_s, ans_a) - seq_logprob(p_s, ans_b)
        gen_a, raw_a = greedy_gen(p_a)
        gen_b, raw_b = greedy_gen(p_b)
        gen_s, raw_s = greedy_gen(p_s)
        g_pass = dg_a > 0 and dg_b < 0
        a_pass = da > 0 and db < 0
        ent_a_ok = _has_entity(gen_a, ent_a) and not _has_entity(gen_a, ent_b)
        ent_b_ok = _has_entity(gen_b, ent_b) and not _has_entity(gen_b, ent_a)
        gold_ok += int(g_pass)
        audio_ok += int(a_pass)
        swapped_flip += int(da > 0) + int(db < 0)
        silence_bias += int(ds > 0)
        entity_exact += int(ent_a_ok) + int(ent_b_ok)
        rows.append({
            "pair_id": pair.get("pair_id"),
            "dg_a": round(dg_a, 3),
            "dg_b": round(dg_b, 3),
            "da": round(da, 3),
            "db": round(db, 3),
            "ds": round(ds, 3),
            "gen_a": gen_a,
            "gen_b": gen_b,
            "gen_s": gen_s,
            "raw_decoded": {"a": raw_a, "b": raw_b, "s": raw_s},
            "ent_a_ok": ent_a_ok,
            "ent_b_ok": ent_b_ok,
            "gold_pass": g_pass,
            "audio_pass": a_pass,
        })

    n = len(pairs)
    receipt = {
        "schema": "duplex-track-b-grounding-screen-v1",
        "checkpoint": str(checkpoint),
        "encoder_id": config.encoder_id,
        "system_prompt": system_prompt,
        "core_meta": core_meta,
        "pairs": n,
        "gold_bidirectional_rate": round(gold_ok / n, 4),
        "audio_bidirectional_rate": round(audio_ok / n, 4),
        "audio_directional_accuracy": round(swapped_flip / (2 * n), 4),
        "entity_exact_match_rate": round(entity_exact / (2 * n), 4),
        "silence_prefers_a_rate": round(silence_bias / n, 4),
        "rows": rows,
    }
    (out_dir / "grounding_screen_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_torch_llm_ce_loop(
    config: TrackBStage1Config,
    records: list[dict],
    *,
    out_dir: Path,
    encoder_path: Path,
    thinker_path: Path,
    stage1_checkpoint: Path | None = None,
    grad_accum: int = 4,
    eval_samples: int = 3,
) -> dict:
    """Train UltravoxProjector end-to-end with real 40-layer frozen Qwen3.6 causal next-token CE loss."""
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

    from duplex_v2.foreground_contract import SYSTEM_NATURAL

    if not records:
        raise ValueError("Expected non-empty Track B records for llm-ce training")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proj_cfg = ProjectorConfig(
        encoder_id=config.encoder_id,
        thinker_id=config.thinker_id,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.hidden_dim,
        projector_act=config.projector_act,
    )
    binding = projector_binding_receipt(proj_cfg)
    projector = build_torch_audio_projector(proj_cfg).to(device)
    if stage1_checkpoint is not None:
        ckpt_data = torch.load(stage1_checkpoint, map_location=device, weights_only=True)
        projector.load_state_dict(ckpt_data["state_dict"])
    projector.train()

    feat_extractor = WhisperFeatureExtractor.from_pretrained(str(encoder_path), local_files_only=True)
    whisper_encoder = WhisperModel.from_pretrained(str(encoder_path), local_files_only=True).encoder.to(
        device=device, dtype=torch.float32
    ).eval()
    for p in whisper_encoder.parameters():
        p.requires_grad_(False)

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), local_files_only=True, fix_mistral_regex=True)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), local_files_only=True)
    text_cfg = AutoConfig.from_pretrained(str(thinker_path), local_files_only=True).text_config
    text_cfg._attn_implementation = "sdpa"
    if device.type == "cuda" and getattr(text_cfg, "model_type", "") == "qwen3_5_moe_text":
        text_cfg._experts_implementation = "grouped_mm"

    core = AutoModelForCausalLM.from_config(text_cfg, torch_dtype=torch.bfloat16)
    index_file = Path(thinker_path) / "model.safetensors.index.json"
    if index_file.exists():
        from safetensors.torch import safe_open

        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_to_keys: dict[str, list[tuple[str, str]]] = {}
        core_state = core.state_dict()
        for src_key, shard in weight_map.items():
            dst_key = src_key.replace("model.language_model.", "model.", 1) if src_key.startswith("model.language_model.") else src_key
            if dst_key in core_state:
                shard_to_keys.setdefault(shard, []).append((src_key, dst_key))
        loaded_state: dict[str, torch.Tensor] = {}
        for shard, pairs in shard_to_keys.items():
            with safe_open(str(Path(thinker_path) / shard), framework="pt", device="cpu") as sf:
                for src_key, dst_key in pairs:
                    loaded_state[dst_key] = sf.get_tensor(src_key)
        core.load_state_dict(loaded_state, strict=False)
        del loaded_state
    else:
        core = AutoModelForCausalLM.from_pretrained(str(thinker_path), torch_dtype=torch.bfloat16, local_files_only=True)

    core = core.to(device)
    for p in core.parameters():
        p.requires_grad_(False)
    core.gradient_checkpointing_enable()
    core.eval()
    embed_layer = core.get_input_embeddings()

    named_params = [
        *[(f"audio_encoder.{n}", p.requires_grad) for n, p in whisper_encoder.named_parameters()],
        *[(f"audio_projector.{n}", p.requires_grad) for n, p in projector.named_parameters()],
        *[(n, p.requires_grad) for n, p in list(core.named_parameters())[:20]],
    ]
    freeze_report = verify_freeze_invariants(named_params, stage=1)

    template_str = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_NATURAL}, {"role": "user", "content": "__AUDIO__"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_text, suffix_text = template_str.split("__AUDIO__", 1)
    prefix_ids = torch.tensor(tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    suffix_ids = torch.tensor(tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        prefix_emb = embed_layer(prefix_ids).to(torch.bfloat16)
        suffix_emb = embed_layer(suffix_ids).to(torch.bfloat16)

    optimizer = torch.optim.AdamW(projector.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _lr_multiplier(s, config.steps, config.warmup_steps),
    )

    k = config.downsample_factor
    loss_history: list[float] = []
    rec_idx = 0

    def _encode_audio(rec: dict, step_seed: int):
        ch0, _ = load_mono_pcm16(Path(rec["ch0_user_wav"]))
        ch1, _ = load_mono_pcm16(Path(rec["ch1_assistant_wav"]))
        echo_cfg = rec.get("echo_mix") or {}
        if config.echo_augmentation and echo_cfg.get("enabled"):
            ch0 = mix_room_echo(ch0, ch1, gain=float(echo_cfg["gain"]), delay_ms=int(echo_cfg["delay_ms"]))
        if step_seed % 3 == 0:
            ch0 = mix_non_speech_impulses(ch0, seed=step_seed, num_impulses=2)
        if "user_start_ms" in rec and "user_end_ms" in rec:
            s_idx = max(0, int(round(int(rec["user_start_ms"]) * SAMPLE_RATE_HZ / 1000.0)))
            e_idx = min(len(ch0), max(s_idx + 1920, int(round(int(rec["user_end_ms"]) * SAMPLE_RATE_HZ / 1000.0))))
            ch0 = ch0[s_idx:e_idx]
        wav_16k = resample_poly(ch0, 2, 3).astype(np.float32)
        est_frames = max(k, int(math.ceil(len(wav_16k) / 16000.0 * 50.0)))
        max_frames = min(1500, ((est_frames + k - 1) // k) * k)
        inputs = feat_extractor([wav_16k], sampling_rate=16_000, return_tensors="pt")
        input_features = inputs["input_features"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            enc_out = whisper_encoder(input_features).last_hidden_state[:, :max_frames, :].float()
        return projector(enc_out).to(torch.bfloat16)

    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            rec = records[rec_idx % len(records)]
            rec_idx += 1
            audio_embeds = _encode_audio(rec, step * grad_accum + micro)
            target_str = str(rec["talker_target"]["text"]) + (tokenizer.eos_token or "")
            target_ids = torch.tensor(tokenizer.encode(target_str, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                target_emb = embed_layer(target_ids).to(torch.bfloat16)
            inputs_embeds = torch.cat([prefix_emb, audio_embeds, suffix_emb, target_emb], dim=1)
            ignore_len = prefix_emb.shape[1] + audio_embeds.shape[1] + suffix_emb.shape[1]
            ignore_labels = torch.full((1, ignore_len), -100, dtype=torch.long, device=device)
            labels = torch.cat([ignore_labels, target_ids], dim=1)
            outputs = core(inputs_embeds=inputs_embeds, labels=labels, use_cache=False)
            loss = outputs.loss / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(projector.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        loss_history.append(round(step_loss, 6))

    projector.eval()
    generations: list[dict] = []
    for i in range(min(eval_samples, len(records))):
        rec = records[i]
        with torch.no_grad():
            audio_embeds = _encode_audio(rec, 9000 + i)
            prompt_embeds = torch.cat([prefix_emb, audio_embeds, suffix_emb], dim=1)
            attn_mask = torch.ones((1, prompt_embeds.shape[1]), dtype=torch.long, device=device)
            gen_ids = core.generate(inputs_embeds=prompt_embeds, attention_mask=attn_mask, max_new_tokens=40, do_sample=False)
        generations.append({
            "episode_id": rec["episode_id"],
            "expected": rec["talker_target"]["text"],
            "generated_from_raw_audio": tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip(),
        })

    ckpt_path = out_dir / "projector_llm_ce.pt"
    torch.save({"state_dict": projector.state_dict(), "projector_binding": binding}, ckpt_path)
    receipt = {
        "schema": "duplex-track-b-llm-ce-receipt-v1",
        "mode": "torch_llm_ce",
        "config": asdict(config),
        "grad_accum": grad_accum,
        "stage1_checkpoint": str(stage1_checkpoint) if stage1_checkpoint else None,
        "projector_binding": binding,
        "freeze_invariants": freeze_report,
        "steps_completed": config.steps,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "loss_history": loss_history,
        "raw_audio_generations": generations,
        "projector_checkpoint": str(ckpt_path),
        "projector_sha256": _sha256_file(ckpt_path),
    }
    (out_dir / "llm_ce_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def render_stage1_slurm_script(
    config: TrackBStage1Config,
    *,
    manifest_path: Path,
    encoder_path: Path,
    thinker_path: Path,
    out_dir: Path,
    image_path: Path,
    partition: str = "workq",
    stage: int | str = 1,
    stage1_checkpoint: Path | None = None,
) -> str:
    """Render an Isambard Slurm sbatch script for Track B Stage 1, Stage 2, or llm-ce alignment."""
    extra = f" \\\n  --stage {stage}"
    if str(stage) in {"2", "llm-ce"} and stage1_checkpoint is not None:
        extra += f' \\\n  --stage1-checkpoint "{stage1_checkpoint}"'
    tag = str(stage).replace("-", "")
    return f"""#!/bin/bash
#SBATCH --job-name=duplex-tb-{tag}
#SBATCH --partition={partition}
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output={out_dir}/slurm-%j.out

set -euo pipefail
export PYTHONPATH="$PWD"

apptainer exec --nv --bind /projects,/lus --pwd "$PWD" \\
  --env "PYTHONPATH=$PWD,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" \\
  "{image_path}" python3 -m duplex_v2.track_b_train \\
  --manifest "{manifest_path}" \\
  --encoder-path "{encoder_path}" \\
  --thinker-path "{thinker_path}" \\
  --out-dir "{out_dir}" \\
  --steps {config.steps} \\
  --batch-size {config.batch_size} \\
  --lr {config.learning_rate}{extra}
"""


def render_stage1_gcp_command(
    config: TrackBStage1Config,
    *,
    manifest_path: Path,
    out_dir: Path,
    zone: str = "europe-west4-c",
    vm_name: str = "duplex-live-h100-c",
) -> str:
    """Render a gcloud compute ssh command to launch Track B Stage 1 on GCP."""
    return (
        f"gcloud compute ssh --zone {zone} {vm_name} --command "
        f"\"cd /opt/duplex-live && PYTHONPATH=/opt/duplex-live /opt/duplex-live/venv/bin/python -m duplex_v2.track_b_train "
        f"--manifest '{manifest_path}' --out-dir '{out_dir}' --steps {config.steps} "
        f"--batch-size {config.batch_size} --lr {config.learning_rate}\""
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track B Stage 1 audio-projector alignment.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for Stage 1 receipts and checkpoints.")
    parser.add_argument("--manifest", type=Path, help="Path to Phase 2 dataset manifest.json.")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run CPU-only synthetic verification.")
    parser.add_argument("--steps", type=int, help="Number of alignment steps.")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--lr", type=float, help="AdamW learning rate.")
    parser.add_argument("--encoder-path", type=Path, help="Local HF Whisper encoder directory.")
    parser.add_argument("--thinker-path", type=Path, help="Local HF Qwen thinker directory.")
    parser.add_argument("--image-path", type=Path, default=Path("/projects/containers/omni-v032-arm64-cpu.sif"))
    parser.add_argument("--partition", default="workq")
    parser.add_argument("--stage", choices=("1", "align", "stage15-distill", "spoken-qa-eval", "duplex-lora", "duplex-grpo", "talker-bridge", "grounding-screen", "llm-ce"), default="1", help="Track B stage.")
    parser.add_argument("--talker-path", type=Path, help="Local HF Qwen3-TTS-12Hz-1.7B-Base directory for --stage talker-bridge.")
    parser.add_argument("--speaker-embed-path", type=Path, help="Optional cached speaker embedding tensor (.pt) for --stage talker-bridge.")
    parser.add_argument("--encoder-id", default="whisper-large-v3-turbo", help="Portable encoder ID from ENCODER_CATALOG.")
    parser.add_argument("--downsample-factor", type=int, default=8, help="Temporal frame stacking factor (1/2 for Nemotron 12.5 Hz, 4/8 for Whisper 50 Hz).")
    parser.add_argument("--kl-weight", type=float, help="Weight on per-token top-K text-teacher KL distillation in --stage align.")
    parser.add_argument("--eval-manifest", type=Path, help="Optional held-out manifest.json for unseen-speaker eval in --stage align.")
    parser.add_argument("--eval-samples", type=int, default=16, help="Number of held-out eval utterances in --stage align.")
    parser.add_argument("--save-every", type=int, default=250, help="Save intermediate checkpoint every N steps in --stage align.")
    parser.add_argument("--system-prompt", help="Override the stage-specific system prompt.")
    parser.add_argument("--lookahead", type=int, default=0, help="Nemotron FastConformer lookahead tokens (0, 3, 6, 13).")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank for --stage duplex-lora.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="Dropout inside LoRALinear for --stage duplex-lora.")
    projector_mode = parser.add_mutually_exclusive_group()
    projector_mode.add_argument("--freeze-projector", dest="freeze_projector", action="store_true")
    projector_mode.add_argument("--unfreeze-projector", dest="freeze_projector", action="store_false")
    parser.set_defaults(freeze_projector=True)
    parser.add_argument("--eval-every", type=int, default=25, help="Run unseen-val CE check every N steps in --stage duplex-lora.")
    parser.add_argument("--replay-manifest", type=Path, help="Optional Stage 1 open-speech manifest for anti-forgetting replay in --stage duplex-lora.")
    parser.add_argument("--replay-ratio", type=float, default=0.25, help="Fraction of Stage 2 micro-batches sampled from --replay-manifest.")
    parser.add_argument("--pairs-json", type=Path, help="JSON list of minimal entity pairs for --stage grounding-screen.")
    parser.add_argument("--stage1-checkpoint", type=Path, help="Stage 1 projector checkpoint.")
    parser.add_argument("--stage2-bundle", type=Path, help="Optional Stage 2 bundle (.pt) with projector + 40-layer LoRA for --stage grounding-screen.")
    parser.add_argument("--render-slurm", type=Path, help="Write Isambard sbatch script to this path and exit.")
    parser.add_argument("--render-gcp", type=Path, help="Write GCP launch command to this path and exit.")
    parser.add_argument("--lora-targets", choices=("full_attn", "all"), help="Defaults to full_attn for SFT and the bundle scope for GRPO.")
    parser.add_argument("--grpo-group-size", type=int, default=6)
    parser.add_argument("--grpo-temp", type=float, default=0.7)
    parser.add_argument("--grpo-candidate-every", type=int, default=40)
    parser.add_argument("--warmup-steps", type=int, default=10)
    args = parser.parse_args(argv)
    grpo = args.stage == "duplex-grpo"
    if args.steps is None:
        args.steps = 120 if grpo else 20
    if args.lr is None:
        args.lr = 5e-6 if grpo else 1e-4
    if args.kl_weight is None:
        args.kl_weight = 0.05 if grpo else 0.1
    cfg = TrackBStage1Config(
        encoder_id=args.encoder_id,
        downsample_factor=args.downsample_factor,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    if args.render_slurm:
        if not args.manifest:
            parser.error("--render-slurm requires --manifest")
        if args.stage == "2" and not args.stage1_checkpoint:
            parser.error("--stage 2 requires --stage1-checkpoint")
        script = render_stage1_slurm_script(
            cfg,
            manifest_path=args.manifest,
            encoder_path=args.encoder_path or Path("/projects/models/whisper-large-v3-turbo"),
            thinker_path=args.thinker_path or Path("/projects/models/Qwen3.6-35B-A3B"),
            out_dir=args.out_dir,
            image_path=args.image_path,
            partition=args.partition,
            stage=args.stage,
            stage1_checkpoint=args.stage1_checkpoint,
        )
        args.render_slurm.parent.mkdir(parents=True, exist_ok=True)
        args.render_slurm.write_text(script, encoding="utf-8")
        print(f"Wrote Slurm script to {args.render_slurm}")
        return 0

    if args.render_gcp:
        if not args.manifest:
            parser.error("--render-gcp requires --manifest")
        cmd = render_stage1_gcp_command(cfg, manifest_path=args.manifest, out_dir=args.out_dir)
        args.render_gcp.parent.mkdir(parents=True, exist_ok=True)
        args.render_gcp.write_text(cmd + "\n", encoding="utf-8")
        print(f"Wrote GCP command to {args.render_gcp}")
        return 0

    if args.stage in {"align", "stage15-distill", "spoken-qa-eval", "duplex-lora", "duplex-grpo", "talker-bridge", "grounding-screen", "llm-ce"}:
        if args.stage == "spoken-qa-eval":
            ckpt_arg = args.stage1_checkpoint or args.stage2_bundle
            if not (args.eval_manifest and ckpt_arg and args.encoder_path and args.thinker_path):
                parser.error("--stage spoken-qa-eval requires --eval-manifest, --stage1-checkpoint (or --stage2-bundle), --encoder-path, and --thinker-path")
            ep = Path(args.eval_manifest)
            if ep.suffix == ".jsonl":
                eval_recs = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
            else:
                em = validate_stage1_manifest(ep)
                eval_recs = [json.loads(l) for l in Path(em["track_b_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            receipt = run_spoken_intelligence_eval(
                cfg,
                eval_recs,
                checkpoint=ckpt_arg,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                out_dir=args.out_dir,
                system_prompt=args.system_prompt or SYSTEM_TRACK_B_AUDIO_NATIVE,
                stage2_bundle=args.stage2_bundle,
            )
            print(json.dumps({k: v for k, v in receipt.items() if k != "rows"}, indent=2))
            return 0
        if args.stage == "grounding-screen":
            ckpt_arg = args.stage1_checkpoint or args.stage2_bundle
            if not (args.pairs_json and ckpt_arg and args.encoder_path and args.thinker_path):
                parser.error("--stage grounding-screen requires --pairs-json, --stage1-checkpoint (or --stage2-bundle), --encoder-path, and --thinker-path")
            pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
            receipt = run_audio_grounding_screen(
                cfg,
                pairs,
                checkpoint=ckpt_arg,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                out_dir=args.out_dir,
                system_prompt=args.system_prompt or GROUNDING_TRANSCRIPTION,
                stage2_bundle=args.stage2_bundle,
            )
            print(json.dumps(receipt, indent=2))
            return 0
        if not (args.manifest and args.encoder_path and args.thinker_path):
            parser.error(f"--stage {args.stage} requires --manifest, --encoder-path, and --thinker-path")
        if args.stage == "duplex-lora" and not args.stage1_checkpoint:
            parser.error("--stage duplex-lora requires --stage1-checkpoint")
        manifest = validate_stage1_manifest(args.manifest)
        records = [
            json.loads(line)
            for line in Path(manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.stage == "stage15-distill":
            if not args.stage1_checkpoint:
                parser.error("--stage stage15-distill requires --stage1-checkpoint")
            replay_recs = None
            if args.replay_manifest:
                rm = validate_stage1_manifest(args.replay_manifest)
                replay_recs = [
                    json.loads(line)
                    for line in Path(rm["track_b_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            receipt = run_torch_stage15_distill_loop(
                cfg,
                records,
                out_dir=args.out_dir,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                stage1_checkpoint=args.stage1_checkpoint,
                replay_records=replay_recs,
                replay_ratio=args.replay_ratio,
                grad_accum=args.grad_accum,
                kl_weight=args.kl_weight,
                save_every_steps=args.save_every,
            )
        elif args.stage == "align":
            eval_recs = None
            if args.eval_manifest:
                eval_manifest = validate_stage1_manifest(args.eval_manifest)
                eval_recs = [
                    json.loads(line)
                    for line in Path(eval_manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            receipt = run_torch_stage1_kl_loop(
                cfg,
                records,
                eval_records=eval_recs,
                stage1_checkpoint=args.stage1_checkpoint,
                out_dir=args.out_dir,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                grad_accum=args.grad_accum,
                kl_weight=args.kl_weight,
                lookahead=args.lookahead,
                eval_samples=args.eval_samples,
                save_every_steps=args.save_every,
                system_prompt=args.system_prompt or "Transcribe accurately in natural British English.",
            )
        elif args.stage == "talker-bridge":
            if not (args.stage1_checkpoint and args.talker_path):
                parser.error("--stage talker-bridge requires --stage1-checkpoint and --talker-path")
            receipt = run_torch_stage3_talker_bridge_loop(
                cfg,
                records,
                stage1_checkpoint=args.stage1_checkpoint,
                out_dir=args.out_dir,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                talker_path=args.talker_path,
                grad_accum=args.grad_accum,
                speaker_embed_path=args.speaker_embed_path,
            )
        elif args.stage == "duplex-grpo":
            if not args.stage2_bundle or not args.stage1_checkpoint or not args.freeze_projector:
                parser.error("GRPO requires --stage2-bundle, --stage1-checkpoint and a frozen projector")
            receipt = run_torch_stage2_duplex_grpo_loop(
                cfg, records, stage1_checkpoint=args.stage1_checkpoint, stage2_bundle=args.stage2_bundle,
                encoder_path=args.encoder_path, thinker_path=args.thinker_path, out_dir=args.out_dir,
                group_size=args.grpo_group_size, temperature=args.grpo_temp, kl_weight=args.kl_weight,
                candidate_every=args.grpo_candidate_every,
                freeze_projector=args.freeze_projector, lora_targets=args.lora_targets,
            )
        elif args.stage == "duplex-lora":
            eval_recs = None
            if args.eval_manifest:
                eval_manifest = validate_stage1_manifest(args.eval_manifest)
                eval_recs = [
                    json.loads(line)
                    for line in Path(eval_manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            replay_recs = None
            if args.replay_manifest:
                replay_manifest = validate_stage1_manifest(args.replay_manifest)
                replay_recs = [
                    json.loads(line)
                    for line in Path(replay_manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            receipt = run_torch_stage2_duplex_lora_loop(
                cfg,
                records,
                eval_records=eval_recs,
                replay_records=replay_recs,
                replay_ratio=args.replay_ratio,
                init_stage2_bundle=args.stage2_bundle,
                stage1_checkpoint=args.stage1_checkpoint,
                out_dir=args.out_dir,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                lora_targets=args.lora_targets or "full_attn",
                lora_rank=args.lora_rank,
                lora_dropout=args.lora_dropout,
                freeze_projector=args.freeze_projector,
                grad_accum=args.grad_accum,
                save_every_steps=args.save_every,
                eval_every_steps=args.eval_every,
                eval_samples=args.eval_samples,
            )
        else:
            receipt = run_torch_llm_ce_loop(
                cfg,
                records,
                stage1_checkpoint=args.stage1_checkpoint,
                out_dir=args.out_dir,
                encoder_path=args.encoder_path,
                thinker_path=args.thinker_path,
                grad_accum=args.grad_accum,
            )
        print(json.dumps(receipt, indent=2))
        return 0

    receipt = run_stage1_projector_training(
        cfg,
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        dry_run_synthetic=args.dry_run_synthetic,
        encoder_path=args.encoder_path,
        thinker_path=args.thinker_path,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
