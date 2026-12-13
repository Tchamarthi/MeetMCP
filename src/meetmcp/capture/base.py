"""Common capture plumbing: block framing, resampling, wall-clock stamping.

Every backend delivers the same thing to the session: 100 ms blocks of
float32 16 kHz mono audio, each stamped with the wall-clock time of its first
sample. Loopback backends deliver *nothing* while the output is silent, which
the chunker relies on (a pause > 0.3 s closes a chunk).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

from ..config import BLOCK_SAMPLES, SAMPLE_RATE

log = logging.getLogger(__name__)

BlockCallback = Callable[[float, np.ndarray], None]


class Resampler:
    """Streaming resampler to 16 kHz mono (soxr), with channel downmix."""

    def __init__(self, in_rate: int, channels: int):
        self.in_rate = int(in_rate)
        self.channels = int(channels)
        self._rs = None
        if self.in_rate != SAMPLE_RATE:
            import soxr

            self._rs = soxr.ResampleStream(self.in_rate, SAMPLE_RATE, 1, dtype="float32")

    def __call__(self, data: np.ndarray, last: bool = False) -> np.ndarray:
        x = np.asarray(data, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        if self._rs is None:
            return x
        return self._rs.resample_chunk(x, last=last)


class BlockFramer:
    """Collects resampled audio into fixed 100 ms blocks with timestamps.

    Timestamps follow a sample clock anchored at the first arrival and
    re-anchored when it drifts from wall-clock time by more than ``max_drift``
    (e.g. after a device pause), so blocks are contiguous while audio is.
    """

    def __init__(self, emit: BlockCallback, max_drift: float = 0.3):
        self.emit = emit
        self.max_drift = max_drift
        self._buf = np.zeros(0, dtype=np.float32)
        self._t: float | None = None  # time of first sample in _buf

    def push(self, samples: np.ndarray, arrival: float | None = None) -> None:
        if samples.size == 0:
            return
        arrival = time.time() if arrival is None else arrival
        start = arrival - samples.size / SAMPLE_RATE
        if self._t is None:
            self._t = start
        else:
            expected = self._t + self._buf.size / SAMPLE_RATE
            if abs(expected - start) > self.max_drift:
                # Discontinuity: emit what we have (padded) and re-anchor.
                self._flush_partial()
                self._t = start
        self._buf = np.concatenate([self._buf, samples.astype(np.float32, copy=False)])
        while self._buf.size >= BLOCK_SAMPLES:
            block, self._buf = self._buf[:BLOCK_SAMPLES], self._buf[BLOCK_SAMPLES:]
            self.emit(self._t, block)
            self._t += BLOCK_SAMPLES / SAMPLE_RATE

    def _flush_partial(self) -> None:
        if self._buf.size and self._t is not None:
            block = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
            block[: self._buf.size] = self._buf
            self.emit(self._t, block)
        self._buf = np.zeros(0, dtype=np.float32)


class LoopbackMixer:
    """Mixes several loopback devices on a shared wall clock (paper IV-A).

    Each device writes its samples into 100 ms wall-clock slots. A slot is
    emitted ``latency`` seconds after it ends, to absorb jitter between
    devices, and only if at least one device produced audio for it; silent
    stretches therefore stay gaps, as with a single loopback device.
    """

    def __init__(self, emit: BlockCallback, latency: float = 0.25):
        self.emit = emit
        self.latency = latency
        self._slots: dict[int, np.ndarray] = {}
        self._dev_end: dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._emitted_upto = -1
        self._thread = threading.Thread(target=self._run, name="meetmcp-mixer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._drain(float("inf"))

    def push(self, device: str, samples: np.ndarray, arrival: float | None = None) -> None:
        if samples.size == 0:
            return
        arrival = time.time() if arrival is None else arrival
        start = arrival - samples.size / SAMPLE_RATE
        with self._lock:
            prev_end = self._dev_end.get(device)
            if prev_end is not None and abs(start - prev_end) < 0.05:
                start = prev_end  # contiguous: follow the device's sample clock
            self._dev_end[device] = start + samples.size / SAMPLE_RATE
            pos = int(round(start * SAMPLE_RATE))
            i = 0
            while i < samples.size:
                slot, off = divmod(pos + i, BLOCK_SAMPLES)
                if slot <= self._emitted_upto:
                    i += BLOCK_SAMPLES - off  # too late, already emitted
                    continue
                k = min(BLOCK_SAMPLES - off, samples.size - i)
                buf = self._slots.get(slot)
                if buf is None:
                    buf = self._slots[slot] = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
                buf[off:off + k] += samples[i:i + k]
                i += k

    def _drain(self, now: float) -> None:
        with self._lock:
            ready = sorted(s for s in self._slots
                           if (s + 1) * BLOCK_SAMPLES / SAMPLE_RATE + self.latency <= now)
            blocks = [(s, self._slots.pop(s)) for s in ready]
            if ready:
                self._emitted_upto = max(self._emitted_upto, ready[-1])
        for s, b in blocks:
            self.emit(s * BLOCK_SAMPLES / SAMPLE_RATE, np.clip(b, -1.0, 1.0))

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            try:
                self._drain(time.time())
            except Exception:
                log.exception("mixer failed")


class CaptureSource:
    """Interface: ``start(callback)`` delivers (t, block) until ``stop()``."""

    name = "source"
    devices: list[str]

    def start(self, callback: BlockCallback) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError
