"""Causal 24 kHz acoustic prosody tracker for Track A streaming hybrid turns."""

from collections import deque
from dataclasses import dataclass
import math
import re


SAMPLE_RATE = 24_000
FRAME_SAMPLES = 1920  # 80 ms at 24 kHz
SUBWINDOW_SAMPLES = 240  # 10 ms at 24 kHz
_VOICED_ENERGY_THRESHOLD = 0.008 ** 2
_MIN_F0_LAG = 60  # 400 Hz at 24 kHz
_MAX_F0_LAG = 320  # 75 Hz at 24 kHz
_MIN_ACF_CORR = 0.35
_WINDOW_FRAMES = 8
_PITCH_SLOPE_ST_PER_S = 2.5
_PROSODY_TAG_RE = re.compile(
    r"^\[prosody pitch=(rising|falling|flat|unvoiced) "
    r"energy=(rising|dropping|steady|quiet) voiced_ms=(\d{1,7})\]$"
)


@dataclass(frozen=True)
class ProsodySummary:
    """Causal summary of recent voiced pitch slope, energy trend, and voiced duration."""

    pitch: str
    energy: str
    voiced_ms: int
    mean_f0_hz: float | None
    pitch_slope_st_per_s: float


def _estimate_f0_hz(frame):
    """Estimate fundamental frequency in Hz via normalized autocorrelation over 75-400 Hz."""
    import numpy as np

    centered = frame - np.mean(frame)
    total_energy = float(np.dot(centered, centered))
    if total_energy <= 1e-10:
        return None
    n = len(centered)
    acf = np.correlate(centered, centered, mode="full")[n - 1:]
    lags = np.arange(_MIN_F0_LAG, _MAX_F0_LAG + 1)
    corrs = []
    for lag in lags:
        if lag >= n:
            break
        prefix_e = float(np.dot(centered[: n - lag], centered[: n - lag]))
        suffix_e = float(np.dot(centered[lag:], centered[lag:]))
        denom = math.sqrt(prefix_e * suffix_e)
        corrs.append((int(lag), float(acf[lag]) / denom if denom > 1e-12 else 0.0))
    if not corrs:
        return None
    global_max = max(c for _, c in corrs)
    if global_max < _MIN_ACF_CORR:
        return None
    threshold = max(_MIN_ACF_CORR, 0.90 * global_max)
    # Pick the first local peak above threshold to avoid subharmonic (2*T0, 3*T0) octave drops.
    for idx in range(1, len(corrs) - 1):
        lag, c = corrs[idx]
        if c >= threshold and c >= corrs[idx - 1][1] and c >= corrs[idx + 1][1]:
            return SAMPLE_RATE / lag
    best_lag, _ = max(corrs, key=lambda item: item[1])
    return SAMPLE_RATE / best_lag


def validate_prosody_tag(tag: str) -> str:
    """Validate a bounded causal prosody tag before inserting into a foreground request."""
    if not isinstance(tag, str) or not _PROSODY_TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid causal prosody tag: {tag!r}")
    return tag


class ProsodyTracker:
    """Zero-lookahead causal prosody tracker over 80 ms 24 kHz float32 microphone frames."""

    def __init__(self, *, window_frames: int = _WINDOW_FRAMES):
        if type(window_frames) is not int or window_frames < 2:
            raise ValueError("Expected at least two frames for prosody trend estimation")
        self._window_frames = window_frames
        self._frame_idx = 0
        self._voiced_frames = 0
        self._recent_voiced: deque[tuple[int, float, float | None]] = deque(maxlen=window_frames)
        self._last_summary = ProsodySummary(
            pitch="unvoiced",
            energy="quiet",
            voiced_ms=0,
            mean_f0_hz=None,
            pitch_slope_st_per_s=0.0,
        )

    @property
    def summary(self) -> ProsodySummary:
        return self._last_summary

    def observe(self, raw) -> ProsodySummary:
        """Consume one 80 ms (1920-sample) 24 kHz float32 frame and update causal summary."""
        import numpy as np

        frame = np.frombuffer(raw, dtype="<f4") if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.float32)
        if len(frame) != FRAME_SAMPLES or not np.isfinite(frame).all() or float(np.abs(frame).max()) > 1.0:
            raise ValueError("Expected 1920 finite 24 kHz samples in [-1, 1]")

        sub_energies = np.mean(frame.reshape(8, SUBWINDOW_SAMPLES) ** 2, axis=1)
        voiced = int(np.count_nonzero(sub_energies >= _VOICED_ENERGY_THRESHOLD)) >= 2
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if voiced:
            self._voiced_frames += 1
            f0 = _estimate_f0_hz(frame)
            self._recent_voiced.append((self._frame_idx, rms, f0))
        self._frame_idx += 1

        self._last_summary = self._summarize()
        return self._last_summary

    def _summarize(self) -> ProsodySummary:
        voiced_ms = self._voiced_frames * 80
        if not self._recent_voiced:
            return ProsodySummary(
                pitch="unvoiced",
                energy="quiet",
                voiced_ms=voiced_ms,
                mean_f0_hz=None,
                pitch_slope_st_per_s=0.0,
            )

        rms_values = [rms for _, rms, _ in self._recent_voiced]
        peak_rms = max(rms_values)
        first_rms = rms_values[0]
        last_rms = rms_values[-1]
        if len(rms_values) >= 2 and peak_rms > 0 and last_rms < 0.72 * peak_rms:
            energy = "dropping"
        elif len(rms_values) >= 2 and first_rms > 0 and last_rms > 1.25 * first_rms:
            energy = "rising"
        else:
            energy = "steady"

        f0_points = [(idx, f0) for idx, _, f0 in self._recent_voiced if f0 is not None]
        if len(f0_points) < 2:
            mean_f0 = f0_points[0][1] if f0_points else None
            return ProsodySummary(
                pitch="unvoiced",
                energy=energy,
                voiced_ms=voiced_ms,
                mean_f0_hz=round(mean_f0, 2) if mean_f0 is not None else None,
                pitch_slope_st_per_s=0.0,
            )

        base_idx, base_f0 = f0_points[0]
        times_s = [(idx - base_idx) * 0.080 for idx, _ in f0_points]
        semitones = [12.0 * math.log2(f0 / base_f0) for _, f0 in f0_points]
        mean_t = sum(times_s) / len(times_s)
        mean_st = sum(semitones) / len(semitones)
        denom = sum((t - mean_t) ** 2 for t in times_s)
        slope = sum((t - mean_t) * (st - mean_st) for t, st in zip(times_s, semitones)) / denom if denom > 1e-12 else 0.0

        if slope > _PITCH_SLOPE_ST_PER_S:
            pitch = "rising"
        elif slope < -_PITCH_SLOPE_ST_PER_S:
            pitch = "falling"
        else:
            pitch = "flat"

        mean_f0 = sum(f0 for _, f0 in f0_points) / len(f0_points)
        return ProsodySummary(
            pitch=pitch,
            energy=energy,
            voiced_ms=voiced_ms,
            mean_f0_hz=round(mean_f0, 2),
            pitch_slope_st_per_s=round(slope, 3),
        )

    def format_tag(self) -> str:
        s = self._last_summary
        return f"[prosody pitch={s.pitch} energy={s.energy} voiced_ms={s.voiced_ms}]"
