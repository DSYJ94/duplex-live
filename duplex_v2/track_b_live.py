"""Wave 4 live serving bridge for Track B modular audio-native Thinker-Talker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from duplex_v2.audio_native import ProjectorConfig, build_torch_audio_projector
from duplex_v2.foreground_contract import SYSTEM_NATURAL
from duplex_v2.track_b_train import (
    _apply_chat_prefix_suffix,
    _causal_crop_and_resample,
    _load_frozen_qwen_text_core,
    _load_portable_ear,
    apply_stage2_lora_bundle,
    build_hidden_state_talker_bridge,
    validate_stage1_manifest,
)


_CHAT_BOUNDARY_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|pad|>")


def _clean_track_b_decoded_text(text: str) -> str:
    out = text or ""
    for tok in _CHAT_BOUNDARY_TOKENS:
        out = out.replace(tok, "")
    return out


def parse_track_b_action_detail(text: str) -> tuple[str, str, str | None]:
    """Classify Track B Thinker output into (floor_action, spoken_text, delegate_query)."""
    raw = (text or "").strip()
    if not raw or raw == "<|stay_silent|>" or raw.startswith("<|stay_silent|>"):
        return "stay_silent", "", None
    if raw == "<|wait|>" or raw.startswith("<|wait|>"):
        return "wait", "", None
    if raw.startswith("<|backchannel|>"):
        return "backchannel", raw[len("<|backchannel|>") :].strip(), None
    if raw.startswith("<|delegate|>"):
        body = raw[len("<|delegate|>") :].strip()
        if "||" in body:
            bridge, query = body.split("||", 1)
            return "delegate", bridge.strip(), (query.strip() or None)
        return "delegate", "Let me check that for you now.", (body or None)
    return "speak", raw, None


def parse_track_b_floor_action(text: str) -> tuple[str, str]:
    """Classify Track B Thinker output into (floor_action, spoken_text)."""
    action, spoken, _ = parse_track_b_action_detail(text)
    return action, spoken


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
        system_prompt: str = SYSTEM_NATURAL,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.downsample_factor = downsample_factor
        self.torch = torch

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
        if talker_bridge_checkpoint is not None and Path(talker_bridge_checkpoint).is_file():
            tb = torch.load(talker_bridge_checkpoint, map_location=self.device, weights_only=True)
            self.talker_bridge = build_hidden_state_talker_bridge(
                d_thinker=int(tb.get("d_thinker", 2048)),
                bottleneck_dim=int(tb.get("bottleneck_dim", 256)),
                d_talker=int(tb.get("d_talker", 2048)),
            ).to(self.device)
            self.talker_bridge.load_state_dict(tb["state_dict"])
            self.talker_bridge.eval()

        self.eos_set = set(self.core_meta["eos_token_ids"])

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
                asst_seg_txt = f"{self._u_to_a_txt}{str(prev_asst_text or '[stayed silent]')}{self._a_close_txt}"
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
        worker = Thread(target=lambda: self.core.generate(**gen_kwargs), daemon=True)
        worker.start()

        prefix_buf = ""
        action_emitted = None
        ttft_ms = None
        for piece in streamer:
            piece = _clean_track_b_decoded_text(piece)
            if not piece:
                continue
            if ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if action_emitted is None:
                prefix_buf += piece
                if prefix_buf.startswith("<") and ">" not in prefix_buf and len(prefix_buf) < 20:
                    continue
                action_emitted, spoken, dq = parse_track_b_action_detail(prefix_buf)
                yield ("floor_action", action_emitted)
                if action_emitted in ("stay_silent", "wait"):
                    break
                if action_emitted == "delegate":
                    if spoken:
                        yield ("text_delta", spoken)
                    if dq:
                        yield ("delegate_query", dq)
                    continue
                if spoken:
                    yield ("text_delta", spoken)
            elif action_emitted == "delegate":
                continue
            else:
                yield ("text_delta", piece)

        worker.join(timeout=5.0)
        if action_emitted is None:
            action_emitted, spoken, dq = parse_track_b_action_detail(prefix_buf)
            yield ("floor_action", action_emitted)
            if spoken and action_emitted not in ("stay_silent", "wait"):
                yield ("text_delta", spoken)
            if action_emitted == "delegate" and dq:
                yield ("delegate_query", dq)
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
        system_prompt: str = SYSTEM_NATURAL,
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
        self.tokenizer = AutoTokenizer.from_pretrained(str(thinker_path), local_files_only=True)
        self._embed_weight = _load_embed_tokens_weight(Path(thinker_path), self.device)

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
                asst_seg = f"{self._u_to_a_txt}{str(prev_asst_text or '[stayed silent]')}{self._a_close_txt}"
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
        prefix_buf = ""
        action_emitted = None
        delegate_buf = ""
        ttft_ms = None
        for piece in self._iter_sse_deltas(payload):
            piece = _clean_track_b_decoded_text(piece)
            if not piece:
                continue
            if ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if action_emitted is None:
                prefix_buf += piece
                if prefix_buf.startswith("<") and ">" not in prefix_buf and len(prefix_buf) < 20:
                    continue
                if prefix_buf.startswith("<|delegate|>") and "||" not in prefix_buf and len(prefix_buf) < 160:
                    continue
                action_emitted, spoken, dq = parse_track_b_action_detail(prefix_buf)
                yield ("floor_action", action_emitted)
                if action_emitted in ("stay_silent", "wait"):
                    break
                if action_emitted == "delegate":
                    if spoken:
                        yield ("text_delta", spoken)
                    delegate_buf = dq or ""
                    continue
                if spoken:
                    yield ("text_delta", spoken)
            elif action_emitted == "delegate":
                delegate_buf += piece
            else:
                yield ("text_delta", piece)

        if action_emitted is None:
            action_emitted, spoken, dq = parse_track_b_action_detail(prefix_buf)
            yield ("floor_action", action_emitted)
            if spoken and action_emitted not in ("stay_silent", "wait"):
                yield ("text_delta", spoken)
            if action_emitted == "delegate":
                delegate_buf = dq or ""
        if action_emitted == "delegate" and delegate_buf.strip():
            yield ("delegate_query", delegate_buf.strip())

        yield (
            "meta",
            {
                "ear_ms": round((t1 - t0) * 1000.0, 1),
                "ttft_ms": ttft_ms if ttft_ms is not None else round((time.monotonic() - t0) * 1000.0, 1),
                "total_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "audio_embeds": audio_embeds.detach(),
            },
        )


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
