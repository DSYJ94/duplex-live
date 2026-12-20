"""Opt-in Silero speech activity gate (TorchScript or ONNX) with deterministic acoustic fallback.

Rejects impulsive non-speech noises (footsteps, desk taps, clicks, cough pops) that fool
RMS-only energy detectors while keeping CPU tests zero-download.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _resample_to_16k(pcm: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    wav = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if wav.size == 0 or sample_rate_hz == 16_000:
        return wav
    from scipy.signal import resample_poly

    if sample_rate_hz == 24_000:
        return resample_poly(wav, 2, 3).astype(np.float32)
    return resample_poly(wav, 16_000, int(sample_rate_hz)).astype(np.float32)


class SpeechActivityGate:
    """Use the configured local Silero model or an offline gate when no path is set."""

    def __init__(
        self,
        *,
        onnx_path: Path | None = None,
        threshold: float = 0.55,
        min_speech_chunks: int = 3,
        chunk_ms: int = 32,
        min_rms: float = 0.015,
        speech_band_ratio_min: float = 0.45,
    ) -> None:
        self.threshold = float(threshold)
        self.min_speech_chunks = max(1, int(min_speech_chunks))
        self.chunk_samples_16k = int(16_000 * chunk_ms / 1000)
        self.min_rms = float(min_rms)
        self.speech_band_ratio_min = float(speech_band_ratio_min)
        self._session = None
        self.backend = "acoustic_formant_fallback"

        self._jit = None
        path = onnx_path if onnx_path is not None else os.environ.get("DUPLEX_SILERO_VAD_PATH")
        if not path:
            return
        # Fail visibly on a broken deployment instead of benchmarking the fallback.
        model = Path(path)
        self.chunk_samples_16k = 512
        if model.suffix.lower() == ".jit":
            import torch

            self._jit = torch.jit.load(str(model), map_location="cpu").eval()
            self.backend = "silero_vad_jit"
        elif model.suffix.lower() == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(model), sess_options=opts, providers=["CPUExecutionProvider"],
            )
            self.backend = "silero_vad_onnx"
        else:
            raise ValueError("Silero model must be a .jit or .onnx file")

    def chunk_probabilities(self, pcm: np.ndarray, *, sample_rate_hz: int = 24_000) -> list[float]:
        """Return per-32 ms-chunk speech probabilities in [0.0, 1.0]."""
        wav = _resample_to_16k(pcm, sample_rate_hz)
        n = self.chunk_samples_16k
        if wav.size < n:
            return []
        if self._jit is not None:
            import torch

            with torch.inference_mode():
                self._jit.reset_states()
                frames = torch.from_numpy(wav.copy()).unfold(0, n, n)
                return [float(self._jit(frame.unsqueeze(0), 16_000).item()) for frame in frames]
        if self._session is not None:
            return self._silero_probs(wav, n)
        return self._acoustic_probs(wav, n)

    def _silero_probs(self, wav_16k: np.ndarray, n: int) -> list[float]:
        # Silero VAD v5 ONNX expects a 64-sample context window prepended to each 512-sample chunk (16 kHz).
        ctx_len = 64 if n == 512 else 0
        context = np.zeros((1, ctx_len), dtype=np.float32) if ctx_len else None
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(16_000, dtype=np.int64)
        probs: list[float] = []
        for start in range(0, wav_16k.size - n + 1, n):
            raw_chunk = wav_16k[start : start + n][None, :]
            if context is not None:
                chunk = np.concatenate([context, raw_chunk], axis=1)
                context = chunk[:, -ctx_len:]
            else:
                chunk = raw_chunk
            out, state = self._session.run(None, {"input": chunk, "state": state, "sr": sr})
            probs.append(float(out.reshape(-1)[0]))
        return probs

    def _acoustic_probs(self, wav_16k: np.ndarray, n: int) -> list[float]:
        """Deterministic speech-formant band (300-3400 Hz) + ZCR/crest gate for zero-download fallback."""
        freqs = np.fft.rfftfreq(n, d=1.0 / 16_000.0)
        speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        window = np.hanning(n).astype(np.float32)
        probs: list[float] = []
        for start in range(0, wav_16k.size - n + 1, n):
            chunk = wav_16k[start : start + n]
            rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
            if rms < self.min_rms:
                probs.append(0.0)
                continue
            spec = np.abs(np.fft.rfft(chunk * window)) ** 2
            total_e = float(np.sum(spec) + 1e-12)
            band_ratio = float(np.sum(spec[speech_mask]) / total_e)
            # Impulsive clicks/taps have extreme peak-to-RMS crest factors (> 6.0).
            crest = float(np.max(np.abs(chunk)) / (rms + 1e-12))
            if band_ratio >= self.speech_band_ratio_min and crest < 6.0:
                probs.append(min(1.0, band_ratio))
            else:
                probs.append(0.0)
        return probs

    def has_speech(self, pcm: np.ndarray, *, sample_rate_hz: int = 24_000) -> bool:
        """True only when >= min_speech_chunks consecutive 32 ms frames pass threshold."""
        run = 0
        for p in self.chunk_probabilities(pcm, sample_rate_hz=sample_rate_hz):
            if p >= self.threshold:
                run += 1
                if run >= self.min_speech_chunks:
                    return True
            else:
                run = 0
        return False

    def has_speech_bytes(self, pcm_bytes: bytes, *, sample_rate_hz: int = 24_000) -> bool:
        if not pcm_bytes:
            return False
        wav = np.frombuffer(pcm_bytes, dtype="<f4")
        return self.has_speech(wav, sample_rate_hz=sample_rate_hz)
