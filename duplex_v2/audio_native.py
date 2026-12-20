"""Track B audio-native Thinker-Talker architecture, projector bindings, and dual Talkers."""

from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re

from duplex_v2.speech import split_complete_sentences


_FREEZE_EXPERT_RE = re.compile(r"(?:^|\.)mlp\.experts\.")
_ENCODER_LORA_RE = re.compile(r"^audio_encoder\..*lora_(?:A|B)\.")
_STAGE1_ALLOWED_RE = re.compile(r"^audio_projector\.")
_STAGE2_ALLOWED_RE = re.compile(
    r"^(?!.*(?:^|\.)experts\.)(?:audio_projector\.|.*lora_(?:A|B)(?:\.|$)|"
    r"(?:model\.)?(?:embed_tokens|lm_head)\.action_delta$|neural_talker\.)"
)


@dataclass(frozen=True)
class AudioEncoderSpec:
    """Frozen streaming audio encoder specification (portable across Thinkers)."""

    encoder_id: str
    model_repo: str
    d_audio: int
    frame_rate_hz: float
    chunk_ms: int
    portable_across_thinkers: bool = True


@dataclass(frozen=True)
class ThinkerSpec:
    """Candidate MoE Thinker specification for Small vs. Large S1 audio-native tracks."""

    thinker_id: str
    model_repo: str
    tier: str
    total_params_b: float
    active_params_b: float
    d_model: int
    min_gpus_fp8: int
    license: str
    native_audio_encoder: str | None = None


ENCODER_CATALOG: dict[str, AudioEncoderSpec] = {
    "nemotron-fastconformer-0.6b": AudioEncoderSpec(
        encoder_id="nemotron-fastconformer-0.6b",
        model_repo="nvidia/nemotron-3.5-asr-streaming-0.6b",
        d_audio=1024,
        frame_rate_hz=12.5,
        chunk_ms=80,
        portable_across_thinkers=True,
    ),
    "qwen-aut-streaming": AudioEncoderSpec(
        encoder_id="qwen-aut-streaming",
        model_repo="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        d_audio=1280,
        frame_rate_hz=25.0,
        chunk_ms=160,
        portable_across_thinkers=True,
    ),
    "whisper-large-v3-causal": AudioEncoderSpec(
        encoder_id="whisper-large-v3-causal",
        model_repo="openai/whisper-large-v3",
        d_audio=1280,
        frame_rate_hz=50.0,
        chunk_ms=160,
        portable_across_thinkers=True,
    ),
    "whisper-large-v3-turbo": AudioEncoderSpec(
        encoder_id="whisper-large-v3-turbo",
        model_repo="openai/whisper-large-v3-turbo",
        d_audio=1280,
        frame_rate_hz=50.0,
        chunk_ms=160,
        portable_across_thinkers=True,
    ),
}


THINKER_CATALOG: dict[str, ThinkerSpec] = {
    "qwen4-35b-a3b": ThinkerSpec(
        thinker_id="qwen4-35b-a3b",
        model_repo="Qwen/Qwen4-35B-A3B",
        tier="small",
        total_params_b=35.0,
        active_params_b=3.8,
        d_model=2048,
        min_gpus_fp8=1,
        license="Apache-2.0",
    ),
    "qwen3.6-35b-a3b": ThinkerSpec(
        thinker_id="qwen3.6-35b-a3b",
        model_repo="Qwen/Qwen3.6-35B-A3B",
        tier="small",
        total_params_b=35.0,
        active_params_b=3.0,
        d_model=2048,
        min_gpus_fp8=1,
        license="Apache-2.0",
    ),
    "qwen3-omni-30b-a3b": ThinkerSpec(
        thinker_id="qwen3-omni-30b-a3b",
        model_repo="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        tier="small",
        total_params_b=30.0,
        active_params_b=3.0,
        d_model=2048,
        min_gpus_fp8=1,
        license="Apache-2.0",
        native_audio_encoder="qwen-aut-streaming",
    ),
    "sov-omni-1-mini": ThinkerSpec(
        thinker_id="sov-omni-1-mini",
        model_repo="salesforce-sovereign-intelligence/SOV-Omni-1-Mini",
        tier="small",
        total_params_b=31.4,
        active_params_b=31.4,
        d_model=5376,
        min_gpus_fp8=1,
        license="Apache-2.0",
        native_audio_encoder="whisper-large-v3-turbo",
    ),
    "qwen3.5-122b-a10b": ThinkerSpec(
        thinker_id="qwen3.5-122b-a10b",
        model_repo="Qwen/Qwen3.5-122B-A10B",
        tier="large",
        total_params_b=122.0,
        active_params_b=10.0,
        d_model=3072,
        min_gpus_fp8=2,
        license="Apache-2.0",
    ),
    "mistral-small-4-119b": ThinkerSpec(
        thinker_id="mistral-small-4-119b",
        model_repo="mistralai/Mistral-Small-4-119B-A6.5B",
        tier="large",
        total_params_b=119.0,
        active_params_b=6.5,
        d_model=4096,
        min_gpus_fp8=2,
        license="Apache-2.0",
    ),
    "gpt-oss-120b": ThinkerSpec(
        thinker_id="gpt-oss-120b",
        model_repo="openai/gpt-oss-120b",
        tier="large",
        total_params_b=117.0,
        active_params_b=5.1,
        d_model=2880,
        min_gpus_fp8=1,
        license="Apache-2.0",
    ),
    "qwen3-235b-a22b": ThinkerSpec(
        thinker_id="qwen3-235b-a22b",
        model_repo="Qwen/Qwen3-235B-A22B",
        tier="large",
        total_params_b=235.0,
        active_params_b=22.0,
        d_model=4096,
        min_gpus_fp8=4,
        license="Apache-2.0",
    ),
}


def select_thinker(thinker_id: str) -> ThinkerSpec:
    if thinker_id not in THINKER_CATALOG:
        raise ValueError(f"Unknown audio-native Thinker: {thinker_id!r}")
    return THINKER_CATALOG[thinker_id]


def thinkers_by_tier(tier: str) -> tuple[ThinkerSpec, ...]:
    if tier not in {"small", "large"}:
        raise ValueError(f"Unsupported Thinker tier: {tier!r}")
    return tuple(spec for spec in THINKER_CATALOG.values() if spec.tier == tier)


@dataclass(frozen=True)
class ProjectorConfig:
    """Per-Thinker 2-layer MLP projector binding a portable encoder to a target Thinker."""

    encoder_id: str
    thinker_id: str
    downsample_factor: int = 4
    hidden_dim: int | None = None
    projector_act: str = "gelu"

    def __post_init__(self):
        if self.encoder_id not in ENCODER_CATALOG:
            raise ValueError(f"Unknown audio encoder: {self.encoder_id!r}")
        if self.thinker_id not in THINKER_CATALOG:
            raise ValueError(f"Unknown Thinker: {self.thinker_id!r}")
        if type(self.downsample_factor) is not int or not 1 <= self.downsample_factor <= 8:
            raise ValueError("Expected integer downsample_factor in [1, 8]")
        if self.hidden_dim is not None and (type(self.hidden_dim) is not int or self.hidden_dim < 64):
            raise ValueError("Expected positive hidden_dim >= 64")
        if self.projector_act not in {"gelu", "swiglu"}:
            raise ValueError(f"Unsupported projector_act: {self.projector_act!r}")
        if self.projector_act == "swiglu" and self.resolved_hidden_dim % 2 != 0:
            raise ValueError("SwiGLU projector requires an even hidden_dim")

    @property
    def encoder(self) -> AudioEncoderSpec:
        return ENCODER_CATALOG[self.encoder_id]

    @property
    def thinker(self) -> ThinkerSpec:
        return THINKER_CATALOG[self.thinker_id]

    @property
    def d_audio(self) -> int:
        return self.encoder.d_audio

    @property
    def d_model(self) -> int:
        return self.thinker.d_model

    @property
    def resolved_hidden_dim(self) -> int:
        return self.hidden_dim if self.hidden_dim is not None else self.d_model


def projector_parameter_count(config: ProjectorConfig) -> int:
    """Count exact trainable parameters of the 2-layer GELU or Ultravox SwiGLU projector."""
    in_dim = config.downsample_factor * config.d_audio
    hid = config.resolved_hidden_dim
    out_dim = config.d_model
    if config.projector_act == "swiglu":
        mid_dim = hid // 2
        return in_dim + (in_dim * hid) + mid_dim + (mid_dim * out_dim)
    linear1 = in_dim * hid + hid
    linear2 = hid * out_dim + out_dim
    layernorm = 2 * out_dim
    return linear1 + linear2 + layernorm


def projector_binding_receipt(config: ProjectorConfig) -> dict:
    """Return a canonical provenance receipt proving projector weights are Thinker-bound."""
    payload = dict(
        schema="duplex-v3-audio-projector-binding-v1",
        encoder_id=config.encoder_id,
        encoder_repo=config.encoder.model_repo,
        encoder_portable=config.encoder.portable_across_thinkers,
        projector_portable=False,
        bound_thinker_id=config.thinker_id,
        bound_thinker_repo=config.thinker.model_repo,
        d_audio=config.d_audio,
        d_model=config.d_model,
        downsample_factor=config.downsample_factor,
        hidden_dim=config.resolved_hidden_dim,
        projector_act=config.projector_act,
        parameter_count=projector_parameter_count(config),
    )
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**payload, "binding_sha256": digest}


def _gelu_numpy(x):
    import numpy as np

    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _layernorm_numpy(x, gamma, beta, eps: float = 1e-5):
    import numpy as np

    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _rmsnorm_numpy(x, weight, eps: float = 1e-6):
    import numpy as np

    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def _silu_numpy(x):
    import numpy as np

    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class AudioProjectorNumpy:
    """Deterministic causal NumPy reference for the GELU or Ultravox SwiGLU audio projector."""

    def __init__(self, config: ProjectorConfig, *, seed: int = 0):
        import numpy as np

        self.config = config
        rng = np.random.default_rng(seed)
        in_dim = config.downsample_factor * config.d_audio
        hid = config.resolved_hidden_dim
        out_dim = config.d_model
        mid_dim = hid // 2 if config.projector_act == "swiglu" else hid
        self.w1 = (rng.standard_normal((in_dim, hid)).astype(np.float32) * (1.0 / math.sqrt(in_dim)))
        self.b1 = np.zeros((hid,), dtype=np.float32)
        self.w2 = (rng.standard_normal((mid_dim, out_dim)).astype(np.float32) * (1.0 / math.sqrt(mid_dim)))
        self.b2 = np.zeros((out_dim,), dtype=np.float32)
        self.ln_pre_weight = np.ones((in_dim,), dtype=np.float32)
        self.ln_mid_weight = np.ones((mid_dim,), dtype=np.float32)
        self.ln_gamma = np.ones((out_dim,), dtype=np.float32)
        self.ln_beta = np.zeros((out_dim,), dtype=np.float32)
        self._chunk_tail = None

    def forward(self, audio_features):
        """Project [batch, T, d_audio] features into [batch, T // k, d_model] embeddings."""
        import numpy as np

        x = np.asarray(audio_features, dtype=np.float32)
        if x.ndim != 3 or x.shape[-1] != self.config.d_audio:
            raise ValueError(f"Expected [batch, T, {self.config.d_audio}] audio features, got {x.shape}")
        k = self.config.downsample_factor
        usable = (x.shape[1] // k) * k
        if usable == 0:
            return np.zeros((x.shape[0], 0, self.config.d_model), dtype=np.float32)
        stacked = x[:, :usable, :].reshape(x.shape[0], usable // k, k * self.config.d_audio)
        if self.config.projector_act == "swiglu":
            normed_pre = _rmsnorm_numpy(stacked, self.ln_pre_weight)
            projected_1 = normed_pre @ self.w1
            values, gates = np.split(projected_1, 2, axis=-1)
            mid = _rmsnorm_numpy(_silu_numpy(gates) * values, self.ln_mid_weight)
            return (mid @ self.w2).astype(np.float32)
        hidden = _gelu_numpy(stacked @ self.w1 + self.b1)
        projected = hidden @ self.w2 + self.b2
        return _layernorm_numpy(projected, self.ln_gamma, self.ln_beta).astype(np.float32)

    def project_chunk(self, audio_chunk):
        """Causal streaming projection buffering remainder frames across chunks."""
        import numpy as np

        chunk = np.asarray(audio_chunk, dtype=np.float32)
        if chunk.ndim != 3 or chunk.shape[-1] != self.config.d_audio:
            raise ValueError(f"Expected [batch, T, {self.config.d_audio}] chunk")
        if self._chunk_tail is not None:
            chunk = np.concatenate((self._chunk_tail, chunk), axis=1)
        k = self.config.downsample_factor
        usable = (chunk.shape[1] // k) * k
        self._chunk_tail = chunk[:, usable:, :] if usable < chunk.shape[1] else None
        if usable == 0:
            return np.zeros((chunk.shape[0], 0, self.config.d_model), dtype=np.float32)
        return self.forward(chunk[:, :usable, :])


def build_torch_audio_projector(config: ProjectorConfig):
    """Build the trainable PyTorch GELU or Ultravox SwiGLU audio projector (lazy-imports torch)."""
    import torch.nn as nn
    import torch.nn.functional as F

    in_dim = config.downsample_factor * config.d_audio
    hid = config.resolved_hidden_dim
    out_dim = config.d_model

    class TorchAudioProjector(nn.Module):
        def __init__(self):
            super().__init__()
            self.downsample_factor = config.downsample_factor
            self.d_audio = config.d_audio
            self.projector_act = config.projector_act
            if config.projector_act == "swiglu":
                mid_dim = hid // 2
                self.ln_pre = nn.RMSNorm(in_dim, eps=1e-6)
                self.linear_1 = nn.Linear(in_dim, hid, bias=False)
                self.ln_mid = nn.RMSNorm(mid_dim, eps=1e-6)
                self.linear_2 = nn.Linear(mid_dim, out_dim, bias=False)
            else:
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hid),
                    nn.GELU(),
                    nn.Linear(hid, out_dim),
                    nn.LayerNorm(out_dim),
                )

        def forward(self, audio_features):
            b, t, d = audio_features.shape
            k = self.downsample_factor
            usable = (t // k) * k
            stacked = audio_features[:, :usable, :].reshape(b, usable // k, k * d)
            if self.projector_act == "swiglu":
                x = self.linear_1(self.ln_pre(stacked))
                values, gates = x.chunk(2, dim=-1)
                return self.linear_2(self.ln_mid(F.silu(gates) * values))
            return self.net(stacked)

    return TorchAudioProjector()


def verify_freeze_invariants(
    named_params: Iterable[tuple[str, bool]],
    *,
    stage: int,
    allow_encoder_lora: bool = False,
) -> dict:
    """Enforce Track B freeze rules: frozen encoder & routed experts, stage-scoped adapters."""
    if stage not in {1, 2}:
        raise ValueError(f"Expected Track B training stage 1 or 2, got {stage!r}")
    allowed = _STAGE1_ALLOWED_RE if stage == 1 else _STAGE2_ALLOWED_RE
    trainable = []
    frozen = 0
    bad = []
    for name, requires_grad in named_params:
        if not requires_grad:
            frozen += 1
            continue
        encoder_lora_ok = allow_encoder_lora and bool(_ENCODER_LORA_RE.match(name))
        if _FREEZE_EXPERT_RE.search(name) or (
            not encoder_lora_ok and (name.startswith("audio_encoder.") or not allowed.match(name))
        ):
            bad.append(name)
        else:
            trainable.append(name)
    if bad:
        raise ValueError(f"Stage {stage} freeze invariant violated by trainable parameters: {bad[:5]}")
    if not trainable:
        raise ValueError(f"Stage {stage} has zero trainable parameters")
    return dict(stage=stage, trainable_count=len(trainable), frozen_count=frozen)


@dataclass
class TalkerChunk:
    """One Thinker output step consumed identically by Path 1 or Path 2 Talkers."""

    text_delta: str = ""
    hidden_state: object | None = None
    voice_embedding: object | None = None
    is_final: bool = False


class QwenTTSTalker:
    """Path 1 Talker: modular Qwen3-TTS consuming streamed Thinker text deltas y_t."""

    mode = "qwen3-tts"

    def __init__(self, speaker):
        if speaker is None or not hasattr(speaker, "frames"):
            raise ValueError("QwenTTSTalker requires a speaker implementing async .frames(text)")
        self.speaker = speaker

    async def stream_pcm(self, chunks: AsyncIterator[TalkerChunk]):
        buffer = ""
        emitted = False
        async with aclosing(chunks) if hasattr(chunks, "aclose") else _async_null(chunks):
            async for chunk in chunks:
                if chunk.text_delta:
                    buffer += chunk.text_delta
                    ready, buffer = split_complete_sentences(buffer, stream=True, first_clause=not emitted)
                    for section in ready:
                        emitted = True
                        async for packet in self.speaker.frames(section):
                            yield packet
                if chunk.is_final and buffer.strip():
                    emitted = True
                    final_section = buffer.strip()
                    buffer = ""
                    async for packet in self.speaker.frames(final_section):
                        yield packet
        if buffer.strip():
            async for packet in self.speaker.frames(buffer.strip()):
                yield packet


@dataclass(frozen=True)
class NeuralTalkerConfig:
    """Configuration for Path 2 hidden-state-conditioned streaming neural codec Talker."""

    d_model: int
    d_speaker: int = 256
    d_hidden: int = 512
    num_codebooks: int = 8
    codebook_size: int = 2048
    frame_rate_hz: float = 12.5
    sample_rate_hz: int = 24_000

    def __post_init__(self):
        for name in ("d_model", "d_speaker", "d_hidden", "num_codebooks", "codebook_size", "sample_rate_hz"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Expected positive integer {name}")


def _default_codec_vocoder(codec_tokens, *, sample_rate_hz: int = 24_000) -> bytes:
    """Deterministic bounded 24 kHz float32 PCM fallback for offline CPU tests without a GPU vocoder."""
    import numpy as np

    steps = len(codec_tokens)
    if steps == 0:
        return b""
    samples_per_step = 1920  # 80 ms per codec packet (12.5 Hz)
    t = np.arange(steps * samples_per_step, dtype=np.float32) / sample_rate_hz
    # Map first codebook token per step to a bounded audible fundamental in [110, 330] Hz.
    freqs = 110.0 + (np.repeat(codec_tokens[:, 0], samples_per_step) % 220)
    pcm = (0.15 * np.sin(2.0 * math.pi * freqs * t)).astype("<f4")
    return pcm.tobytes()


class NeuralHiddenStateTalker:
    """Path 2 Talker: causal streaming codec generator conditioned on (h_t, y_t, e_spk)."""

    mode = "neural-talker"

    def __init__(
        self,
        config: NeuralTalkerConfig,
        *,
        vocoder=None,
        default_voice_embedding=None,
        seed: int = 7,
    ):
        import numpy as np

        self.config = config
        self.vocoder = vocoder or (lambda tokens: _default_codec_vocoder(tokens, sample_rate_hz=config.sample_rate_hz))
        rng = np.random.default_rng(seed)
        self.w_proj = rng.standard_normal((config.d_model, config.d_hidden)).astype(np.float32) * (1.0 / math.sqrt(config.d_model))
        self.b_proj = np.zeros((config.d_hidden,), dtype=np.float32)
        self.w_gamma = rng.standard_normal((config.d_speaker, config.d_hidden)).astype(np.float32) * (1.0 / math.sqrt(config.d_speaker))
        self.w_beta = rng.standard_normal((config.d_speaker, config.d_hidden)).astype(np.float32) * (1.0 / math.sqrt(config.d_speaker))
        self.ln_gamma = np.ones((config.d_hidden,), dtype=np.float32)
        self.ln_beta = np.zeros((config.d_hidden,), dtype=np.float32)
        self.rvq_heads = rng.standard_normal((config.num_codebooks, config.d_hidden, config.codebook_size)).astype(np.float32) * (
            1.0 / math.sqrt(config.d_hidden)
        )
        if default_voice_embedding is not None:
            emb = np.asarray(default_voice_embedding, dtype=np.float32)
            if emb.shape != (config.d_speaker,):
                raise ValueError(f"Expected default voice embedding shape ({config.d_speaker},), got {emb.shape}")
            self.default_voice_embedding = emb
        else:
            self.default_voice_embedding = np.ones((config.d_speaker,), dtype=np.float32) / math.sqrt(config.d_speaker)

    def predict_codebooks(self, hidden_states, voice_embedding=None):
        """Predict [steps, num_codebooks] discrete RVQ tokens from Thinker hidden states and speaker vector."""
        import numpy as np

        h = np.asarray(hidden_states, dtype=np.float32)
        if h.ndim == 1:
            h = h[None, :]
        if h.ndim != 2 or h.shape[1] != self.config.d_model:
            raise ValueError(f"Expected hidden states [steps, {self.config.d_model}], got {h.shape}")
        spk = self.default_voice_embedding if voice_embedding is None else np.asarray(voice_embedding, dtype=np.float32)
        if spk.shape != (self.config.d_speaker,):
            raise ValueError(f"Expected voice embedding shape ({self.config.d_speaker},), got {spk.shape}")

        normed = _layernorm_numpy(h @ self.w_proj + self.b_proj, self.ln_gamma, self.ln_beta)
        gamma = spk @ self.w_gamma
        beta = spk @ self.w_beta
        modulated = (1.0 + gamma) * normed + beta
        logits = np.einsum("sd,kdv->skv", modulated, self.rvq_heads)
        return np.argmax(logits, axis=-1).astype(np.int64)

    async def stream_pcm(self, chunks: AsyncIterator[TalkerChunk]):
        async with aclosing(chunks) if hasattr(chunks, "aclose") else _async_null(chunks):
            async for chunk in chunks:
                if chunk.hidden_state is None:
                    continue
                tokens = self.predict_codebooks(chunk.hidden_state, chunk.voice_embedding)
                pcm = self.vocoder(tokens)
                if pcm:
                    packet_bytes = 1920 * 4
                    for offset in range(0, len(pcm), packet_bytes):
                        yield pcm[offset:offset + packet_bytes]


class _async_null:
    def __init__(self, obj):
        self._obj = obj

    async def __aenter__(self):
        return self._obj

    async def __aexit__(self, *_):
        return False


def build_talker(
    mode: str,
    *,
    speaker=None,
    config: NeuralTalkerConfig | None = None,
    vocoder=None,
    default_voice_embedding=None,
):
    """Instantiate either Path 1 (qwen3-tts) or Path 2 (neural-talker) behind one interface."""
    if mode == "qwen3-tts":
        return QwenTTSTalker(speaker)
    if mode == "neural-talker":
        if config is None:
            raise ValueError("NeuralHiddenStateTalker requires a NeuralTalkerConfig")
        return NeuralHiddenStateTalker(
            config,
            vocoder=vocoder,
            default_voice_embedding=default_voice_embedding,
        )
    raise ValueError(f"Unsupported Track B talker mode: {mode!r}")


def build_torch_neural_talker(config: NeuralTalkerConfig):
    """Build the trainable PyTorch Path 2 FiLM-conditioned RVQ codec Talker (lazy-imports torch)."""
    import torch
    import torch.nn as nn

    class TorchNeuralTalker(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(config.d_model, config.d_hidden)
            self.norm = nn.LayerNorm(config.d_hidden)
            self.gamma = nn.Linear(config.d_speaker, config.d_hidden)
            self.beta = nn.Linear(config.d_speaker, config.d_hidden)
            self.heads = nn.ModuleList(
                [nn.Linear(config.d_hidden, config.codebook_size) for _ in range(config.num_codebooks)]
            )

        def forward(self, hidden_states, voice_embedding):
            h = self.norm(self.proj(hidden_states))
            g = self.gamma(voice_embedding).unsqueeze(1)
            b = self.beta(voice_embedding).unsqueeze(1)
            modulated = (1.0 + g) * h + b
            return torch.stack([head(modulated) for head in self.heads], dim=-2)

    return TorchNeuralTalker()
