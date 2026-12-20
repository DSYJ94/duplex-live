"""Wave 4 live serving bridge for Track B modular audio-native Thinker-Talker."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import time

import numpy as np

from duplex_v2.audio_native import ProjectorConfig, build_torch_audio_projector
from duplex_v2.foreground_contract import (
    DELEGATE_TOKEN, SYSTEM_TRACK_B_AUDIO_NATIVE, TRACK_B_ACTIONS,
    ensure_track_b_action_tokens, track_b_history_reply,
)
from duplex_v2.track_b_train import (
    _apply_chat_prefix_suffix,
    _causal_crop_and_resample,
    _grpo_numbers,
    _load_frozen_qwen_text_core,
    _load_portable_ear,
    apply_stage2_lora_bundle,
    build_hidden_state_talker_bridge,
    copy_action_rows,
    validate_stage1_manifest,
)


_CHAT_BOUNDARY_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|pad|>")


def _clean_track_b_decoded_text(text: str) -> str:
    out = text or ""
    for tok in _CHAT_BOUNDARY_TOKENS:
        out = out.replace(tok, "")
    return out


_DELEGATE_META = re.compile(
    r"^(?:please\s+)?(?:delegate(?:\s+this(?:\s+(?:task|calculation|question|request))?)?"
    r"|hand\s+this\s+off(?:\s+to\s+the\s+background\s+(?:model|worker))?"
    r"|pass\s+this\s+to\s+the\s+background\s+(?:model|worker)"
    r"|use\s+the\s+background\s+(?:model|worker)\s+to)\b[\s:.,;-]*", re.I
)


def _strip_delegate_meta_prefix(query: str) -> str:
    original = query.strip()
    cleaned = _DELEGATE_META.sub("", original, count=1)
    if not cleaned or cleaned == original or _grpo_numbers(cleaned) != _grpo_numbers(original):
        return original
    return cleaned[:1].upper() + cleaned[1:]


def _delegate_parts(body: str):
    bridge, query = _split_delegate(body)
    return bridge, _strip_delegate_meta_prefix(query) if query else None


def _split_delegate(body: str):
    # Keep segment boundaries until after extracting the first bridge.
    segments = body.split(DELEGATE_TOKEN)
    for token in TRACK_B_ACTIONS:
        segments = [s.replace(token, " ") for s in segments]
    clean = " ".join(s.strip() for s in segments if s.strip())
    if "||" not in clean:
        return "Let me check that for you now.", clean or None
    left, _, query = clean.rpartition("||")
    fallback = "I'll work that out for you."
    if not query.strip():
        return fallback, left.split("||")[-1].strip() or None
    bridge = next((s.partition("||")[0].strip() for s in segments if s.strip()), "")
    if len(segments) > 1:
        bridge = re.split(r"(?<=[.!?])\s+", bridge, maxsplit=1)[0]
    if not bridge or _grpo_numbers(bridge) or "|" in bridge or "<" in bridge:
        bridge = fallback
    return bridge, query.strip()


def parse_track_b_action_detail(text: str, *, preserve_trailing_space=False) -> tuple[str, str, str | None]:
    """Classify Track B Thinker output into (floor_action, spoken_text, delegate_query)."""
    clean = str.lstrip if preserve_trailing_space else str.strip
    raw = clean(text or "")
    if not raw or raw.startswith(("<|stay_silent|>", "[stayed silent]")):
        return "stay_silent", "", None
    if raw == "<|wait|>" or raw.startswith("<|wait|>"):
        return "wait", "", None
    if raw.startswith("<|backchannel|>"):
        return "backchannel", clean(_spoken_fragment(raw[len("<|backchannel|>"):])), None
    if raw.startswith("<|delegate|>"):
        return "delegate", *_delegate_parts(raw[len(DELEGATE_TOKEN):])
    return "speak", clean(_spoken_fragment(raw)), None


def _spoken_fragment(text):
    # Speech ends at the first protocol delimiter, even across token boundaries.
    return re.split(r"[<|]", text, maxsplit=1)[0]


def _clean_stream_pieces(pieces):
    """Hold only incomplete chat boundaries, including EOS split across deltas."""
    pending = ""
    for chunk in pieces:
        piece = _clean_track_b_decoded_text(pending + chunk)
        pending = ""
        start = piece.rfind("<")
        if start >= 0 and any(t.startswith(piece[start:]) for t in _CHAT_BOUNDARY_TOKENS):
            pending, piece = piece[start:], piece[:start]
        if piece:
            yield piece
    if pending:
        yield pending


def _stream_actions(pieces):
    """Parse either backend at arbitrary token boundaries, including a split ||."""
    prefix = ""
    action = None
    for piece in _clean_stream_pieces(pieces):
        if action == "delegate":
            prefix += piece
        elif action is not None:
            spoken = _spoken_fragment(piece)
            if spoken:
                yield "text_delta", spoken
            if spoken != piece:
                return
        else:
            prefix = (prefix + piece).lstrip()
            if not prefix or any(t.startswith(prefix) and t != prefix
                                 for t in (*TRACK_B_ACTIONS, "[stayed silent]")):
                continue
            # A separator alone can still end the turn. In that case its left
            # side is the task and must never have been queued for playback.
            if prefix.startswith(DELEGATE_TOKEN):
                tail = prefix.rpartition("||")[2].lstrip()
                if "||" not in prefix or not tail or tail.startswith(("<", "|")):
                    continue
            action, spoken, _ = parse_track_b_action_detail(prefix, preserve_trailing_space=True)
            yield "floor_action", action
            if action in ("stay_silent", "wait"):
                return
            if spoken:
                yield "text_delta", spoken
            if action in ("speak", "backchannel"):
                body = prefix if action == "speak" else prefix[len("<|backchannel|>"):]
                if body != _spoken_fragment(body):
                    return
    if action is None:
        action, spoken, query = parse_track_b_action_detail(prefix)
        yield "floor_action", action
        if spoken:
            yield "text_delta", spoken
    if action == "delegate":
        _, _, query = parse_track_b_action_detail(prefix)
        if query:
            yield "delegate_query", query


def parse_track_b_floor_action(text: str) -> tuple[str, str]:
    """Classify Track B Thinker output into (floor_action, spoken_text)."""
    action, spoken, _ = parse_track_b_action_detail(text)
    return action, spoken


def build_stage3_residual_talker_bridge(
    d_thinker: int = 2048,
    bottleneck_dim: int = 512,
    d_talker: int = 2048,
    *,
    max_ratio: float = 0.30,
):
    """Build Stage 3 v4/v5 Qwen3-Omni-style bounded zero-init residual Thinker->Talker bridge."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if max_ratio <= 0.0 or max_ratio > 1.0:
        raise ValueError(f"Expected max_ratio in (0, 1], got {max_ratio}")

    class Stage3ResidualTalkerBridge(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_thinker = int(d_thinker)
            self.bottleneck_dim = int(bottleneck_dim)
            self.d_talker = int(d_talker)
            self.max_ratio = float(max_ratio)
            self.down = nn.Linear(self.d_thinker, self.bottleneck_dim, bias=False)
            self.out_proj = nn.Linear(self.bottleneck_dim, self.d_talker, bias=False)
            nn.init.zeros_(self.out_proj.weight)
            self.gate = nn.Parameter(torch.zeros(()))

        def forward(self, thinker_hidden, native_text_proj):
            x = F.layer_norm(
                F.silu(self.down(F.layer_norm(thinker_hidden.float(), (self.d_thinker,)))),
                (self.bottleneck_dim,),
            )
            z = self.out_proj(x)
            unit = z / (1.0 + z.square().mean(dim=-1, keepdim=True)).sqrt()
            ref = native_text_proj.float()
            ref_rms = ref.square().mean(dim=-1, keepdim=True).sqrt()
            out = ref + self.max_ratio * self.gate.tanh() * ref_rms * unit
            return out.to(dtype=native_text_proj.dtype)

    return Stage3ResidualTalkerBridge()


def load_talker_bridge_checkpoint(checkpoint_path: Path, device) -> tuple[object, str]:
    """Load either a Stage 3 v4/v5 residual bridge or legacy Stage 3 v1/v2 bridge."""
    import torch

    tb = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    state_dict = tb["state_dict"]
    if "gate" in state_dict and "out_proj.weight" in state_dict:
        bridge = build_stage3_residual_talker_bridge(
            d_thinker=int(tb.get("d_thinker", 2048)),
            bottleneck_dim=int(tb.get("bottleneck_dim", 512)),
            d_talker=int(tb.get("d_talker", 2048)),
            max_ratio=float(tb.get("max_ratio", 0.30)),
        ).to(device)
        bridge.load_state_dict(state_dict)
        bridge.eval()
        return bridge, "residual_v5"
    bridge = build_hidden_state_talker_bridge(
        d_thinker=int(tb.get("d_thinker", 2048)),
        bottleneck_dim=int(tb.get("bottleneck_dim", 256)),
        d_talker=int(tb.get("d_talker", 2048)),
    ).to(device)
    bridge.load_state_dict(state_dict)
    bridge.eval()
    return bridge, "legacy_v2"


class TrackBAudioNativeEngine:
    """Portable Ear -> SwiGLU Bridge -> 40-Layer Qwen3.6 (+LoRA) -> Optional Codec Talker Bridge."""

    def __init__(
        self,
        *,
        encoder_id: str,
        encoder_path: Path,
        thinker_path: Path,
        stage2_bundle: Path,
        talker_bridge_checkpoint: Path | None = None,
        downsample_factor: int = 4,
        hidden_dim: int = 4096,
        projector_act: str = "swiglu",
        system_prompt: str = SYSTEM_TRACK_B_AUDIO_NATIVE,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.downsample_factor = downsample_factor
        from threading import Lock

        self.torch = torch
        # Superseded microphone probes may still be unwinding their generation threads.
        self._forward_lock = Lock()

        proj_cfg = ProjectorConfig(
            encoder_id=encoder_id,
            thinker_id="qwen3.6-35b-a3b",
            downsample_factor=downsample_factor,
            hidden_dim=hidden_dim,
            projector_act=projector_act,
        )
        self.projector = build_torch_audio_projector(proj_cfg).to(self.device)
        bundle = torch.load(stage2_bundle, map_location=self.device, weights_only=True)
        self.projector.load_state_dict(bundle.get("state_dict") or bundle["projector_state_dict"])
        self.projector.eval()

        _, self.encode_wave_16k = _load_portable_ear(encoder_id, Path(encoder_path), self.device)
        self.core, self.tokenizer, self.core_meta = _load_frozen_qwen_text_core(Path(thinker_path), self.device)
        if "action_rows" in bundle:
            ensure_track_b_action_tokens(self.tokenizer, self.core.get_input_embeddings().weight.shape[0])
        self.wrapped_lora_count = apply_stage2_lora_bundle(self.core, bundle, self.device, alpha=1.0)
        self.core.eval()

        self.embed_layer = self.core.get_input_embeddings()
        self.system_prompt = system_prompt
        prefix_text, suffix_text = _apply_chat_prefix_suffix(self.tokenizer, system_prompt)
        p_ids = torch.tensor(self.tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
        s_ids = torch.tensor(self.tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            self.prefix_emb = self.embed_layer(p_ids).to(torch.bfloat16)
            self.suffix_emb = self.embed_layer(s_ids).to(torch.bfloat16)
            # Pre-encode template segments for zero-ASR audio-native multi-turn memory.
            # Always include a user placeholder so Qwen3.6's Jinja chat template validates cleanly.
            sys_u_turn = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "__AUDIO__"}],
                tokenize=False,
                add_generation_prompt=False,
            )
            self._sys_u_open_txt, self._u_close_txt = sys_u_turn.split("__AUDIO__", 1)
            pair_turn = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "__U__"}, {"role": "assistant", "content": "__A__"}],
                tokenize=False,
                add_generation_prompt=False,
            )
            u_prefix_full, rest = pair_turn.split("__U__", 1)
            u_to_a, a_close = rest.split("__A__", 1)
            sys_only = u_prefix_full[: len(self._sys_u_open_txt)]
            self._u_open_emb = self.embed_layer(
                torch.tensor(self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
            ).to(torch.bfloat16)
            self._sys_emb = self.embed_layer(
                torch.tensor(self.tokenizer.encode(sys_only.replace("<|im_start|>user\n", ""), add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
            ).to(torch.bfloat16)
            self._u_to_a_txt = u_to_a
            self._a_close_txt = a_close
            self._u_close_emb = self.embed_layer(
                torch.tensor(self.tokenizer.encode(self._u_close_txt, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
            ).to(torch.bfloat16)

        self.talker_bridge = None
        self.talker_bridge_kind = None
        if talker_bridge_checkpoint is not None and Path(talker_bridge_checkpoint).is_file():
            self.talker_bridge, self.talker_bridge_kind = load_talker_bridge_checkpoint(
                Path(talker_bridge_checkpoint), self.device
            )

        self.last_prompt_embeds = None
        self.eos_set = set(self.core_meta["eos_token_ids"])

    def extract_aligned_hidden_states(self, spoken_text: str, *, prompt_embeds=None):
        """Run one teacher-forced Thinker forward to extract token-aligned final hidden states [1, T, D]."""
        torch = self.torch
        p_emb = prompt_embeds if prompt_embeds is not None else self.last_prompt_embeds
        txt = (spoken_text or "").strip()
        if p_emb is None or not txt:
            return None, []
        ids_list = self.tokenizer.encode(txt, add_special_tokens=False)
        if not ids_list:
            return None, []
        ids = torch.tensor([ids_list], dtype=torch.long, device=self.device)
        with self._forward_lock, torch.no_grad():
            full_in = torch.cat([p_emb.to(device=self.device, dtype=torch.bfloat16), self.embed_layer(ids).to(torch.bfloat16)], dim=1)
            out = self.core(inputs_embeds=full_in, output_hidden_states=True, logits_to_keep=1, use_cache=False)
            hidden = out.hidden_states[-1][:, -ids.shape[1] :, :].detach()
        pieces = self.tokenizer.convert_ids_to_tokens(ids_list)
        return hidden, pieces

    def _prefix_suffix_embeds(self, history: list[dict] | tuple[dict, ...] | None = None):
        if not history:
            return self.prefix_emb, self.suffix_emb
        torch = self.torch
        prefix_text, suffix_text = _apply_chat_prefix_suffix(self.tokenizer, self.system_prompt, history=list(history))
        p_ids = torch.tensor(self.tokenizer.encode(prefix_text, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
        s_ids = torch.tensor(self.tokenizer.encode(suffix_text, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.embed_layer(p_ids).to(torch.bfloat16), self.embed_layer(s_ids).to(torch.bfloat16)

    def _assemble_prompt_embeds(
        self,
        audio_embeds,
        *,
        history: list[dict] | tuple[dict, ...] | None = None,
        audio_history: list[tuple] | tuple[tuple, ...] | None = None,
    ):
        torch = self.torch
        if audio_history:
            segs = [self._sys_emb]
            for prev_audio_emb, prev_asst_text in audio_history:
                segs.append(self._u_open_emb)
                segs.append(prev_audio_emb.to(device=self.device, dtype=torch.bfloat16))
                asst_seg_txt = f"{self._u_to_a_txt}{track_b_history_reply(prev_asst_text)}{self._a_close_txt}"
                a_ids = torch.tensor(self.tokenizer.encode(asst_seg_txt, add_special_tokens=False), dtype=torch.long, device=self.device).unsqueeze(0)
                segs.append(self.embed_layer(a_ids).to(torch.bfloat16))
            segs.append(self._u_open_emb)
            segs.append(audio_embeds)
            segs.append(self.suffix_emb)
            return torch.cat(segs, dim=1)
        prefix_emb, suffix_emb = self._prefix_suffix_embeds(history)
        return torch.cat([prefix_emb, audio_embeds, suffix_emb], dim=1)

    def respond_from_pcm(
        self,
        wav_pcm: np.ndarray,
        *,
        sample_rate_hz: int = 24_000,
        max_new_tokens: int = 64,
        history: list[dict] | tuple[dict, ...] | None = None,
        audio_history: list[tuple] | tuple[tuple, ...] | None = None,
    ) -> dict:
        from scipy.signal import resample_poly

        wav = np.asarray(wav_pcm, dtype=np.float32)
        if sample_rate_hz == 24_000:
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32)
        elif sample_rate_hz == 16_000:
            wav_16k = wav
        else:
            wav_16k = resample_poly(wav, 16_000, sample_rate_hz).astype(np.float32)

        torch = self.torch
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.no_grad():
            enc_out = self.encode_wave_16k(wav_16k, downsample_k=self.downsample_factor)
            audio_embeds = self.projector(enc_out).to(torch.bfloat16)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.monotonic()

        with torch.no_grad():
            prompt_embeds = self._assemble_prompt_embeds(
                audio_embeds, history=history, audio_history=audio_history
            )
            self.last_prompt_embeds = prompt_embeds.detach()
            attn_mask = torch.ones((1, prompt_embeds.shape[1]), dtype=torch.long, device=self.device)
            gen_ids = self.core.generate(
                inputs_embeds=prompt_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.core_meta["eos_token_ids"],
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.monotonic()

        toks = gen_ids[0].tolist()
        raw_text = _clean_track_b_decoded_text(
            self.tokenizer.decode(gen_ids[0], skip_special_tokens=False)
        ).strip()
        action, spoken = parse_track_b_floor_action(raw_text)
        return {
            "raw_text": raw_text,
            "text": spoken,
            "floor_action": action,
            "stopped_on_eos": any(tok in self.eos_set for tok in toks),
            "ear_ms": round((t1 - t0) * 1000.0, 1),
            "thinker_ms": round((t2 - t1) * 1000.0, 1),
            "total_ms": round((t2 - t0) * 1000.0, 1),
        }

    def respond_stream_from_pcm(
        self,
        wav_pcm: np.ndarray,
        *,
        sample_rate_hz: int = 24_000,
        max_new_tokens: int = 64,
        history: list[dict] | tuple[dict, ...] | None = None,
        audio_history: list[tuple] | tuple[tuple, ...] | None = None,
    ):
        """Stream (event_kind, payload) from raw PCM via TextIteratorStreamer without ASR.

        Event kinds:
          - ("meta", {"ear_ms": ..., "ttft_ms": ..., "total_ms": ...})
          - ("floor_action", "stay_silent" | "wait" | "backchannel" | "speak")
          - ("text_delta", str)
        """
        from threading import Thread
        from scipy.signal import resample_poly
        from transformers import TextIteratorStreamer

        wav = np.asarray(wav_pcm, dtype=np.float32)
        if sample_rate_hz == 24_000:
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32)
        elif sample_rate_hz == 16_000:
            wav_16k = wav
        else:
            wav_16k = resample_poly(wav, 16_000, sample_rate_hz).astype(np.float32)

        torch = self.torch
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.no_grad():
            enc_out = self.encode_wave_16k(wav_16k, downsample_k=self.downsample_factor)
            audio_embeds = self.projector(enc_out).to(torch.bfloat16)
            prompt_embeds = self._assemble_prompt_embeds(
                audio_embeds, history=history, audio_history=audio_history
            )
            self.last_prompt_embeds = prompt_embeds.detach()
            attn_mask = torch.ones((1, prompt_embeds.shape[1]), dtype=torch.long, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.monotonic()

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=False)
        gen_kwargs = dict(
            inputs_embeds=prompt_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.core_meta["eos_token_ids"],
            streamer=streamer,
        )
        errors = []

        def generate():
            try:
                with self._forward_lock:
                    self.core.generate(**gen_kwargs)
            except Exception as exc:
                errors.append(exc)
                streamer.end()  # Unblock the consumer on a generation worker error.

        worker = Thread(target=generate, daemon=True)
        worker.start()
        ttft_ms = None
        for event in _stream_actions(streamer):
            if ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
            yield event
        worker.join(timeout=5.0)
        if errors:
            raise errors[0]
        yield (
            "meta",
            {
                "ear_ms": round((t1 - t0) * 1000.0, 1),
                "ttft_ms": ttft_ms if ttft_ms is not None else round((time.monotonic() - t0) * 1000.0, 1),
                "total_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "audio_embeds": audio_embeds.detach(),
            },
        )


def encode_prompt_embeds_b64(embeds_tensor) -> str:
    """Serialize a 2D (seq_len, hidden) or 3D (1, seq_len, hidden) bf16 tensor for vLLM /v1/completions."""
    import base64
    import io
    import torch

    t = embeds_tensor.detach()
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 2:
        raise ValueError(f"Expected 2D (seq_len, hidden) prompt_embeds, got shape {tuple(t.shape)}")
    buf = io.BytesIO()
    torch.save(t.to(device="cpu", dtype=torch.bfloat16).contiguous(), buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_embed_tokens_weight(thinker_path: Path, device):
    """Load only model.embed_tokens.weight (~0.5 GB bf16) from a safetensors export without the 40-layer LLM."""
    import torch
    from safetensors import safe_open

    index_path = thinker_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for cand in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
            if cand in weight_map:
                shard_path = thinker_path / weight_map[cand]
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    return f.get_tensor(cand).to(device=device, dtype=torch.bfloat16)
    single = thinker_path / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            for cand in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
                if cand in f.keys():
                    return f.get_tensor(cand).to(device=device, dtype=torch.bfloat16)
    raise FileNotFoundError(f"Could not find embed_tokens.weight under {thinker_path}")


class VLLMTrackBAudioNativeEngine:
    """Fast Track B serving bridge using vLLM 0.34.0 --enable-prompt-embeds (~26 ms Thinker TTFT).

    Loads ONLY the Portable Ear (~1.6 GB), 25M SwiGLU EarBridge, and embed_tokens.weight (~0.5 GB),
    sending assembled [prefix_emb, audio_embeds, suffix_emb] over loopback HTTP SSE to vLLM /v1/completions.
    """

    def __init__(
        self,
        *,
        vllm_url: str,
        vllm_model: str,
        encoder_id: str,
        encoder_path: Path,
        thinker_path: Path,
        projector_checkpoint: Path,
        downsample_factor: int = 4,
        hidden_dim: int = 4096,
        projector_act: str = "swiglu",
        system_prompt: str = SYSTEM_TRACK_B_AUDIO_NATIVE,
        device: str | None = None,
        http_stream_fn=None,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self.vllm_url = vllm_url.rstrip("/")
        self.vllm_model = vllm_model
        self.downsample_factor = downsample_factor
        self.system_prompt = system_prompt
        self.torch = torch
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._http_stream_fn = http_stream_fn

        proj_cfg = ProjectorConfig(
            encoder_id=encoder_id,
            thinker_id="qwen3.6-35b-a3b",
            downsample_factor=downsample_factor,
            hidden_dim=hidden_dim,
            projector_act=projector_act,
        )
        self.projector = build_torch_audio_projector(proj_cfg).to(self.device)
        ckpt = torch.load(projector_checkpoint, map_location=self.device, weights_only=True)
        self.projector.load_state_dict(ckpt.get("state_dict") or ckpt["projector_state_dict"])
        self.projector.eval()

        _, self.encode_wave_16k = _load_portable_ear(encoder_id, Path(encoder_path), self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(thinker_path), local_files_only=True, fix_mistral_regex=True
        )
        self._embed_weight = _load_embed_tokens_weight(Path(thinker_path), self.device)
        if "action_rows" in ckpt:
            ensure_track_b_action_tokens(self.tokenizer, self._embed_weight.shape[0])
            copy_action_rows(self._embed_weight, ckpt["action_rows"]["embed_tokens"])

        prefix_text, suffix_text = _apply_chat_prefix_suffix(self.tokenizer, system_prompt)
        with torch.no_grad():
            self.prefix_emb = self._embed_text(prefix_text)
            self.suffix_emb = self._embed_text(suffix_text)
            pair_turn = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "__U__"}, {"role": "assistant", "content": "__A__"}],
                tokenize=False,
                add_generation_prompt=False,
            )
            u_prefix_full, rest = pair_turn.split("__U__", 1)
            self._u_to_a_txt, self._a_close_txt = rest.split("__A__", 1)
            sys_only = u_prefix_full.replace("<|im_start|>user\n", "")
            self._sys_emb = self._embed_text(sys_only)
            self._u_open_emb = self._embed_text("<|im_start|>user\n")

    def _embed_text(self, text: str):
        torch = self.torch
        ids = torch.tensor(self.tokenizer.encode(text, add_special_tokens=False), dtype=torch.long, device=self.device)
        return self._embed_weight[ids].unsqueeze(0).to(torch.bfloat16)

    def _assemble_prompt_embeds(self, audio_embeds, *, audio_history: list[tuple] | tuple[tuple, ...] | None = None):
        torch = self.torch
        if audio_history:
            segs = [self._sys_emb]
            for prev_audio_emb, prev_asst_text in audio_history:
                segs.append(self._u_open_emb)
                segs.append(prev_audio_emb.to(device=self.device, dtype=torch.bfloat16))
                asst_seg = f"{self._u_to_a_txt}{track_b_history_reply(prev_asst_text)}{self._a_close_txt}"
                segs.append(self._embed_text(asst_seg))
            segs.append(self._u_open_emb)
            segs.append(audio_embeds)
            segs.append(self.suffix_emb)
            return torch.cat(segs, dim=1)
        return torch.cat([self.prefix_emb, audio_embeds, self.suffix_emb], dim=1)

    def _iter_sse_deltas(self, payload: dict):
        import urllib.request

        if self._http_stream_fn is not None:
            yield from self._http_stream_fn(f"{self.vllm_url}/v1/completions", payload)
            return
        req = urllib.request.Request(
            f"{self.vllm_url}/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("text") or ""
                    if delta:
                        yield delta

    def respond_stream_from_pcm(
        self,
        wav_pcm: np.ndarray,
        *,
        sample_rate_hz: int = 24_000,
        max_new_tokens: int = 96,
        audio_history: list[tuple] | tuple[tuple, ...] | None = None,
    ):
        from scipy.signal import resample_poly

        wav = np.asarray(wav_pcm, dtype=np.float32)
        if sample_rate_hz == 24_000:
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32)
        elif sample_rate_hz == 16_000:
            wav_16k = wav
        else:
            wav_16k = resample_poly(wav, 16_000, sample_rate_hz).astype(np.float32)

        torch = self.torch
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.no_grad():
            enc_out = self.encode_wave_16k(wav_16k, downsample_k=self.downsample_factor)
            audio_embeds = self.projector(enc_out).to(torch.bfloat16)
            prompt_embeds = self._assemble_prompt_embeds(audio_embeds, audio_history=audio_history)
            b64_embeds = encode_prompt_embeds_b64(prompt_embeds)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.monotonic()

        payload = {
            "model": self.vllm_model,
            "prompt_embeds": b64_embeds,
            "max_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "stream": True,
            "skip_special_tokens": False,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }
        ttft_ms = None
        for event in _stream_actions(self._iter_sse_deltas(payload)):
            if ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
            yield event

        yield (
            "meta",
            {
                "ear_ms": round((t1 - t0) * 1000.0, 1),
                "ttft_ms": ttft_ms if ttft_ms is not None else round((time.monotonic() - t0) * 1000.0, 1),
                "total_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "audio_embeds": audio_embeds.detach(),
            },
        )


class Stage3ResidualCodecSpeaker:
    """Live Track B Neural Codec Talker coupling Qwen3-TTS with Stage 3 v5 Thinker hidden-state residual.

    Streams 24 kHz float32 (<f4) PCM packets (480-sample startup packet, then 1920-sample 80 ms packets)
    using asyncio.to_thread so GPU synthesis never blocks the WebSocket barge-in event loop.
    """

    def __init__(
        self,
        *,
        tts_model_path: Path | None = None,
        talker_bridge_checkpoint: Path,
        track_b_engine: TrackBAudioNativeEngine | None = None,
        reference_wav: Path | None = None,
        repetition_penalty: float = 1.10,
        max_new_tokens: int = 384,
        device: str | None = None,
        tts_backend=None,
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.track_b_engine = track_b_engine
        self.repetition_penalty = float(repetition_penalty)
        self.max_new_tokens = int(max_new_tokens)
        self.bridge, self.bridge_kind = load_talker_bridge_checkpoint(Path(talker_bridge_checkpoint), self.device)
        if self.bridge_kind != "residual_v5":
            raise ValueError(f"Stage3ResidualCodecSpeaker requires a Stage 3 v4/v5 residual checkpoint, got {self.bridge_kind}")

        if tts_backend is not None:
            self.qwen_tts = tts_backend
        else:
            if tts_model_path is None:
                raise ValueError("tts_model_path is required when tts_backend is not supplied")
            from qwen_tts import Qwen3TTSModel

            self.qwen_tts = Qwen3TTSModel.from_pretrained(
                str(tts_model_path),
                device_map=str(self.device),
                dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            self.qwen_tts.model.eval().requires_grad_(False)

        self.voice_clone_prompt = None
        if reference_wav is not None and Path(reference_wav).is_file() and hasattr(self.qwen_tts, "create_voice_clone_prompt"):
            self.voice_clone_prompt = self.qwen_tts.create_voice_clone_prompt(
                ref_audio=str(reference_wav),
                x_vector_only_mode=True,
            )
            if isinstance(self.voice_clone_prompt, list):
                self.voice_clone_prompt = self.qwen_tts._prompt_items_to_voice_clone_prompt(self.voice_clone_prompt)

    def synthesize_pcm_sync(self, text: str, *, thinker_hidden=None, thinker_pieces: list[str] | None = None) -> np.ndarray:
        """Synthesize 24 kHz mono float32 PCM waveform with bounded residual hidden-state conditioning."""
        torch = self.torch
        clean = (text or "").strip()
        if not clean:
            return np.zeros(480, dtype=np.float32)

        if thinker_hidden is None and self.track_b_engine is not None and hasattr(self.track_b_engine, "extract_aligned_hidden_states"):
            thinker_hidden, thinker_pieces = self.track_b_engine.extract_aligned_hidden_states(clean)

        q = self.qwen_tts
        m = q.model
        talk = m.talker
        ids = q._tokenize_texts([q._build_assistant_text(clean)])
        content = ids[0][:, 3:-5]
        tts_pieces = q.processor.tokenizer.convert_ids_to_tokens(content[0].tolist())

        hook = None
        try:
            with torch.no_grad():
                embedded = talk.get_text_embeddings()(content)
                native = talk.text_projection(embedded)
                if (
                    thinker_hidden is not None
                    and thinker_hidden.shape == native.shape
                    and (not thinker_pieces or tts_pieces == list(thinker_pieces))
                ):
                    cond = self.bridge(thinker_hidden.to(self.device), native)

                    def _replace(_module, args, result):
                        if args and args[0].shape == embedded.shape and torch.equal(args[0], embedded):
                            return cond.to(dtype=result.dtype, device=result.device)
                        return result

                    hook = talk.text_projection.register_forward_hook(_replace)

                gen_kwargs = dict(
                    input_ids=ids,
                    languages=["English"],
                    non_streaming_mode=True,
                    do_sample=False,
                    subtalker_dosample=False,
                    repetition_penalty=self.repetition_penalty,
                    max_new_tokens=self.max_new_tokens,
                )
                if self.voice_clone_prompt is not None:
                    gen_kwargs["voice_clone_prompt"] = self.voice_clone_prompt
                    gen_kwargs["ref_ids"] = [None]  # x-vector-only prompt has no reference transcript.
                codes, _ = m.generate(**gen_kwargs)
                waves, sr = m.speech_tokenizer.decode([{"audio_codes": codes[0]}])
        finally:
            if hook is not None:
                hook.remove()

        if int(sr) != 24_000:
            raise ValueError(f"Expected 24000 Hz output from Qwen3-TTS speech_tokenizer, got {sr}")
        wav = np.asarray(waves[0], dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return np.zeros(480, dtype=np.float32)
        return np.clip(wav, -1.0, 1.0).astype("<f4", copy=False)

    async def frames(self, text: str):
        """Yield 20 ms startup packet (480 samples) then 80 ms packets (1920 samples) as <f4 bytes."""
        import asyncio

        from duplex_v2.speech import split_complete_sentences

        sentences, tail = split_complete_sentences(text)
        for sentence in (*sentences, tail.strip()):
            if not sentence:
                continue
            wav = await asyncio.to_thread(self.synthesize_pcm_sync, sentence)
            yield wav[:480].astype("<f4", copy=False).tobytes()
            for offset in range(480, wav.size, 1920):
                yield wav[offset:offset + 1920].astype("<f4", copy=False).tobytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-id", default="whisper-large-v3-turbo")
    parser.add_argument("--downsample-factor", type=int, default=4)
    parser.add_argument("--encoder-path", type=Path, required=True)
    parser.add_argument("--thinker-path", type=Path, required=True)
    parser.add_argument("--stage2-bundle", type=Path, required=True)
    parser.add_argument("--talker-bridge", type=Path)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--eval-all-silence", action="store_true", help="Evaluate every conditional_silence_and_wake_cue row in eval_manifest.")
    parser.add_argument("--eval-audio-history", action="store_true", help="Use zero-ASR history_audio_turns embeddings when present.")
    parser.add_argument("--eval-wait-audit", action="store_true", help="Evaluate <|wait|> mid-utterance hold vs speak rows.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = validate_stage1_manifest(args.eval_manifest)
    all_recs = [
        json.loads(line)
        for line in Path(manifest["track_b_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.eval_all_silence:
        recs = [r for r in all_recs if r.get("regime") == "conditional_silence_and_wake_cue"]
    elif args.eval_wait_audit:
        recs = [r for r in all_recs if r.get("regime") in ("mid_utterance_wait", "mid_utterance_speak_control")]
        if not recs:
            recs = [r for r in all_recs if r.get("thinker_target") == "<|wait|>" or r.get("crop_ratio") is not None]
    else:
        recs = all_recs[: args.max_samples]

    engine = TrackBAudioNativeEngine(
        encoder_id=args.encoder_id,
        encoder_path=args.encoder_path,
        thinker_path=args.thinker_path,
        stage2_bundle=args.stage2_bundle,
        talker_bridge_checkpoint=args.talker_bridge,
        downsample_factor=args.downsample_factor,
    )
    rows = []
    for i, rec in enumerate(recs):
        wav_16k = _causal_crop_and_resample(rec, echo_augmentation=False)
        audio_history = None
        history = None
        if args.eval_audio_history and rec.get("history_audio_turns"):
            audio_history = []
            for turn in rec["history_audio_turns"]:
                t_wav = turn.get("user_wav")
                if not t_wav or not Path(t_wav).is_file():
                    continue
                h_wav = _causal_crop_and_resample({"ch0_user_wav": t_wav}, echo_augmentation=False)
                if len(h_wav) > 16_000 * 15:
                    h_wav = h_wav[-(16_000 * 15) :]
                with engine.torch.no_grad():
                    h_emb = engine.projector(
                        engine.encode_wave_16k(h_wav, downsample_k=engine.downsample_factor)
                    ).to(engine.torch.bfloat16)
                audio_history.append((h_emb, str(turn.get("assistant_text") or "")))
        else:
            history = rec.get("history") or None
        res = engine.respond_from_pcm(
            wav_16k, sample_rate_hz=16_000, history=history, audio_history=audio_history
        )
        res["episode_id"] = rec.get("episode_id", f"eval-{i}")
        res["regime"] = rec.get("regime")
        res["source"] = rec.get("source")
        res["has_history"] = bool(history or audio_history)
        res["used_audio_history"] = bool(audio_history)
        expected = str(rec.get("thinker_target") or (rec.get("talker_target") or {}).get("text") or "")
        res["expected"] = expected
        expected_action, _ = parse_track_b_floor_action(expected)
        res["expected_action"] = expected_action
        rows.append(res)

    # Drop first warmup row from latency summary.
    lat_rows = rows[1:] if len(rows) > 1 else rows
    receipt = {
        "schema": "duplex-track-b-live-replay-v1",
        "wrapped_lora_count": engine.wrapped_lora_count,
        "has_talker_bridge": engine.talker_bridge is not None,
        "eval_all_silence": bool(args.eval_all_silence),
        "samples": len(rows),
        "eos_rate": round(sum(1 for r in rows if r["stopped_on_eos"]) / float(max(1, len(rows))), 4),
        "median_ear_ms": round(float(np.median([r["ear_ms"] for r in lat_rows])), 1) if lat_rows else 0.0,
        "median_thinker_ms": round(float(np.median([r["thinker_ms"] for r in lat_rows])), 1) if lat_rows else 0.0,
        "median_total_ms": round(float(np.median([r["total_ms"] for r in lat_rows])), 1) if lat_rows else 0.0,
        "rows": rows,
    }
    if args.eval_all_silence and rows:
        exp_silent = [r for r in rows if r["expected_action"] == "stay_silent"]
        exp_speak = [r for r in rows if r["expected_action"] != "stay_silent"]
        pred_silent = [r for r in rows if r["floor_action"] == "stay_silent"]
        tp = sum(1 for r in exp_silent if r["floor_action"] == "stay_silent")
        fp = sum(1 for r in exp_speak if r["floor_action"] == "stay_silent")
        fn = len(exp_silent) - tp
        wake_released = sum(1 for r in exp_speak if r["floor_action"] == "speak")
        receipt["silence_audit"] = {
            "expected_silent": len(exp_silent),
            "expected_speak": len(exp_speak),
            "predicted_silent": len(pred_silent),
            "tp_silent": tp,
            "fp_silent": fp,
            "fn_silent_leak": fn,
            "silence_recall": round(tp / float(max(1, len(exp_silent))), 4),
            "silence_precision": round(tp / float(max(1, tp + fp)), 4),
            "wake_release_accuracy": round(wake_released / float(max(1, len(exp_speak))), 4),
        }
    if args.eval_wait_audit and rows:
        exp_wait = [r for r in rows if r["expected_action"] == "wait"]
        exp_non_wait = [r for r in rows if r["expected_action"] != "wait"]
        tp_w = sum(1 for r in exp_wait if r["floor_action"] == "wait")
        fp_w = sum(1 for r in exp_non_wait if r["floor_action"] == "wait")
        rel_w = sum(1 for r in exp_non_wait if r["floor_action"] == "speak")
        receipt["wait_audit"] = {
            "expected_wait": len(exp_wait),
            "expected_speak": len(exp_non_wait),
            "tp_wait": tp_w,
            "fp_wait": fp_w,
            "wait_recall": round(tp_w / float(max(1, len(exp_wait))), 4),
            "wait_precision": round(tp_w / float(max(1, tp_w + fp_w)), 4),
            "speak_release_accuracy": round(rel_w / float(max(1, len(exp_non_wait))), 4),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
