"""Two-stream setup for E2/E3: Me = headset of channel 0, Others = sum of the
other three headsets; plus the simulated loudspeaker-to-microphone path (E3)."""

from __future__ import annotations

import numpy as np

import corpus as C
from common import load

SR = 16000


def speaker_mask(n: int, words, speaker: str, margin: float = 0.3, fade: float = 0.02) -> np.ndarray:
    """Gain that keeps a headset only around its own speaker's annotated words.

    AMI headset microphones also pick up the other people in the room. Summed into
    an Others stream, that crosstalk would put the user's own voice into the
    speaker reference, which never happens in a real call."""
    g = np.zeros(n, dtype=np.float32)
    for w in words:
        if w.speaker == speaker:
            a, b = int(max(0, w.start - margin) * SR), int(min(n / SR, w.end + margin) * SR)
            g[a:b] = 1.0
    k = max(1, int(fade * SR))
    return np.convolve(g, np.ones(k, np.float32) / k, mode="same")


def two_stream(meeting: str, seconds: float | None, mask_crosstalk: bool = False
               ) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    chans = C.ami_channels(meeting)
    tracks = {ch: load(C.ami_audio(meeting, f"Headset-{ch}"), seconds) for ch in sorted(chans)}
    if mask_crosstalk:
        words = C.ami_words(meeting)
        tracks = {ch: x * speaker_mask(len(x), words, chans[ch]) for ch, x in tracks.items()}
    n = min(len(x) for x in tracks.values())
    me = tracks[0][:n]
    others = np.clip(sum(tracks[ch][:n] for ch in tracks if ch != 0), -1, 1).astype(np.float32)
    return me, others, chans[0], [chans[ch] for ch in sorted(chans) if ch != 0]


def _fft_convolve(x: np.ndarray, h: np.ndarray, block: int = 1 << 18) -> np.ndarray:
    """Overlap-add FFT convolution (memory-bounded for long audio)."""
    m = len(h)
    nfft = 1 << int(np.ceil(np.log2(block + m - 1)))
    H = np.fft.rfft(h, nfft)
    y = np.zeros(len(x) + m - 1, dtype=np.float64)
    for i in range(0, len(x), block):
        seg = x[i:i + block]
        out = np.fft.irfft(np.fft.rfft(seg, nfft) * H, nfft)[: len(seg) + m - 1]
        y[i:i + len(out)] += out
    return y[: len(x)].astype(np.float32)


def _lowpass_fir(cutoff_hz: float = 3400.0, taps: int = 101) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff_hz / SR * n) * np.hamming(taps)
    return h / h.sum()


def _room_response(rt60: float = 0.3, seed: int = 0) -> np.ndarray:
    """Exponentially decaying noise tail after a direct path (energy -60 dB at rt60)."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60) * 0.3
    h[0] = 1.0
    return h / np.sqrt((h ** 2).sum())


def voiced_rms(x: np.ndarray, thr: float = 0.005, frame: int = 480) -> float:
    nf = len(x) // frame
    f = x[: nf * frame].reshape(nf, frame).astype(np.float64)
    r = np.sqrt((f ** 2).mean(axis=1))
    v = r[r >= thr]
    return float(np.sqrt((v ** 2).mean())) if len(v) else 0.0


def simulated_leak(others: np.ndarray, me: np.ndarray, delay_s: float = 0.06, rt60: float = 0.3) -> np.ndarray:
    """Others as heard by the user's microphone: 60 ms delay, low-pass, room
    response with RT60 0.3 s, scaled to the level of the user's own speech."""
    h = np.convolve(_lowpass_fir(), _room_response(rt60))
    y = _fft_convolve(others.astype(np.float64), h)
    d = int(delay_s * SR)
    y = np.concatenate([np.zeros(d, np.float32), y])[: len(others)]
    a, b = voiced_rms(y), voiced_rms(me)
    return (y * (b / a if a > 0 else 0.0)).astype(np.float32)
