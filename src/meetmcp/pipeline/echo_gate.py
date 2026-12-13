"""Envelope-correlation echo gate (paper IV-C, audio stage).

When the call plays through speakers, the microphone also records the other
participants. For each microphone chunk we take the time-aligned speaker
audio from a rolling reference buffer, reduce both to 30 ms loudness
envelopes, estimate the lag (within +-300 ms) by maximizing the correlation
of their log-envelopes, and compute a local correlation in a ~1 s sliding
window. A loud microphone frame is the user's own voice if the speakers are
silent around it, or if the microphone envelope does *not* follow the
speaker envelope (local correlation below 0.5). Leaked speaker audio follows
the speaker envelope closely; the user talking over the speakers breaks it.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config import SAMPLE_RATE, Config
from .chunker import Chunk

_EPS = 1e-6


class ReferenceBuffer:
    """Rolling, wall-clock-indexed buffer of the Others (speaker) stream.

    Time ranges for which nothing was captured (silent loopback) read back as
    zeros, which is exactly what the speakers played.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._blocks: deque[tuple[float, np.ndarray]] = deque()
        self._lock = threading.Lock()

    def write(self, t: float, block: np.ndarray) -> None:
        with self._lock:
            self._blocks.append((t, block))
            horizon = t - self.seconds
            while self._blocks and self._blocks[0][0] + len(self._blocks[0][1]) / SAMPLE_RATE < horizon:
                self._blocks.popleft()

    def read(self, t0: float, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        t1 = t0 + n / SAMPLE_RATE
        with self._lock:
            blocks = list(self._blocks)
        for bt, b in blocks:
            bend = bt + len(b) / SAMPLE_RATE
            if bend <= t0 or bt >= t1:
                continue
            dst = int(round((bt - t0) * SAMPLE_RATE))
            src = 0
            if dst < 0:
                src, dst = -dst, 0
            k = min(len(b) - src, n - dst)
            if k > 0:
                out[dst:dst + k] += b[src:src + k]
        return out


def frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    nf = len(x) // frame
    if nf == 0:
        return np.zeros(0, dtype=np.float64)
    f = x[: nf * frame].astype(np.float64).reshape(nf, frame)
    return np.sqrt(np.mean(f * f, axis=1))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def _sliding_corr(a: np.ndarray, b: np.ndarray, win: int) -> np.ndarray:
    """Pearson correlation of a and b in a centred window around each frame."""
    n = len(a)
    out = np.zeros(n, dtype=np.float64)
    half = win // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = _pearson(a[lo:hi], b[lo:hi]) if hi - lo >= 3 else 0.0
    return out


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i < min_len:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _dilate(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or not mask.any():
        return mask
    out = mask.copy()
    idx = np.flatnonzero(mask)
    for d in range(1, k + 1):
        out[np.clip(idx - d, 0, len(mask) - 1)] = True
        out[np.clip(idx + d, 0, len(mask) - 1)] = True
    return out


@dataclass
class GateResult:
    chunk: Chunk | None      # None if dropped as echo-only
    own_s: float
    lag_frames: int
    frames: int
    own_mask: np.ndarray


class EchoGate:
    def __init__(self, cfg: Config, reference: ReferenceBuffer):
        self.cfg = cfg
        self.ref = reference
        self.frame = int(round(cfg.echo_frame_s * SAMPLE_RATE))  # 480

    def process(self, chunk: Chunk) -> GateResult:
        cfg, F = self.cfg, self.frame
        L = cfg.echo_lag_frames
        mic_env = frame_rms(chunk.audio, F)
        nf = len(mic_env)
        if nf == 0:
            return GateResult(None, 0.0, 0, 0, np.zeros(0, bool))

        # Reference with +-L frames of margin for the lag search.
        ref_audio = self.ref.read(chunk.start - L * F / SAMPLE_RATE, (nf + 2 * L) * F)
        ref_env_full = frame_rms(ref_audio, F)
        if ref_env_full.max(initial=0.0) < cfg.energy_threshold:
            # Speakers silent for the whole chunk: everything is the user.
            own = mic_env >= cfg.energy_threshold
            return GateResult(chunk, float(own.sum()) * cfg.echo_frame_s, 0, nf, own)

        mic_log = np.log(mic_env + _EPS)
        ref_log_full = np.log(ref_env_full + _EPS)

        # Lag: positive means the microphone lags the speaker.
        best_lag, best_c = 0, -np.inf
        for lag in range(-L, L + 1):
            seg = ref_log_full[L - lag: L - lag + nf]
            c = _pearson(mic_log, seg)
            if c > best_c:
                best_c, best_lag = c, lag
        ref_env = ref_env_full[L - best_lag: L - best_lag + nf]
        ref_log = ref_log_full[L - best_lag: L - best_lag + nf]

        local = _sliding_corr(mic_log, ref_log, cfg.echo_window_frames)

        # "Speakers silent around it": no loud reference frame in the window.
        half = cfg.echo_window_frames // 2
        ref_loud = ref_env >= cfg.energy_threshold
        csum = np.concatenate([[0], np.cumsum(ref_loud)])
        lo = np.clip(np.arange(nf) - half, 0, nf)
        hi = np.clip(np.arange(nf) + half + 1, 0, nf)
        speakers_silent = (csum[hi] - csum[lo]) == 0

        loud = mic_env >= cfg.energy_threshold
        own = loud & (speakers_silent | (local < cfg.echo_corr_threshold))
        min_run = max(1, int(round(cfg.echo_min_run_s / cfg.echo_frame_s)))
        own = _remove_short_runs(own, min_run)
        own = _dilate(own, cfg.echo_dilate_frames)

        own_s = float(own.sum()) * cfg.echo_frame_s
        if own_s + 1e-9 < cfg.echo_min_own_s:
            return GateResult(None, own_s, best_lag, nf, own)

        gain = np.where(own, 1.0, cfg.echo_gain).astype(np.float32)
        g = np.repeat(gain, F)
        if len(g) < len(chunk.audio):
            g = np.concatenate([g, np.full(len(chunk.audio) - len(g), gain[-1], np.float32)])
        audio = (chunk.audio * g).astype(np.float32)
        gated = Chunk(chunk.stream, chunk.start, audio, chunk.voiced_s, chunk.reason)
        return GateResult(gated, own_s, best_lag, nf, own)
