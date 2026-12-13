"""Energy-gated chunker (paper IV-B).

A chunk ends when
  * at least ``chunk_min_s`` has been collected and the signal stayed below the
    energy threshold for ``chunk_end_silence_s``, or
  * it reaches ``chunk_max_s``, or
  * the stream pauses (no blocks) for more than ``chunk_end_gap_s``; loopback
    capture delivers nothing while the output device is silent. The pause is
    measured both between block timestamps and, in ``tick``, from the time the
    last block *arrived*: blocks reach the session a few hundred ms after their
    audio (mixer latency), which must not count as a pause.

A pre-roll of a few blocks keeps first syllables, and chunks with less than
``min_voiced_s`` of voiced audio are discarded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config import BLOCK_SECONDS, SAMPLE_RATE, Config


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


@dataclass
class Chunk:
    stream: str          # "Me" or "Others"
    start: float         # wall-clock seconds of first sample
    audio: np.ndarray    # float32, 16 kHz mono
    voiced_s: float
    reason: str

    @property
    def end(self) -> float:
        return self.start + len(self.audio) / SAMPLE_RATE


class Chunker:
    def __init__(self, stream: str, cfg: Config):
        self.stream = stream
        self.cfg = cfg
        self._preroll: deque[tuple[float, np.ndarray]] = deque(maxlen=cfg.preroll_blocks)
        self._blocks: list[np.ndarray] = []
        self._start: float | None = None
        self._samples = 0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._last_end: float | None = None
        self._last_arrival: float | None = None
        self.last_voice: float | None = None  # wall-clock time of last voiced block

    # -- state ------------------------------------------------------------
    @property
    def open_start(self) -> float | None:
        """Start time of the chunk being collected, if any."""
        return self._start

    @property
    def buffered(self) -> bool:
        return self._start is not None

    # -- input ------------------------------------------------------------
    def feed(self, t: float, block: np.ndarray, arrival: float | None = None) -> list[Chunk]:
        """Add a block starting at wall-clock ``t``; ``arrival`` is when it was delivered."""
        out: list[Chunk] = []
        dur = len(block) / SAMPLE_RATE
        self._last_arrival = t + dur if arrival is None else arrival
        if self._last_end is not None and t - self._last_end > self.cfg.chunk_end_gap_s:
            out += self._close("gap")
            self._preroll.clear()
        self._last_end = t + dur

        voiced = rms(block) >= self.cfg.energy_threshold
        if voiced:
            self.last_voice = t + dur

        if self._start is None:
            if voiced:
                self._start = self._preroll[0][0] if self._preroll else t
                self._blocks = [b for _, b in self._preroll]
                self._samples = sum(len(b) for b in self._blocks)
                self._voiced_s = 0.0
                self._silence_s = 0.0
                self._preroll.clear()
            else:
                self._preroll.append((t, block))
                return out

        self._blocks.append(block)
        self._samples += len(block)
        if voiced:
            self._voiced_s += dur
            self._silence_s = 0.0
        else:
            self._silence_s += dur

        length = self._samples / SAMPLE_RATE
        if length >= self.cfg.chunk_max_s - 1e-9:
            out += self._close("max")
        elif length >= self.cfg.chunk_min_s and self._silence_s >= self.cfg.chunk_end_silence_s - 1e-9:
            out += self._close("silence")
        return out

    def tick(self, now: float) -> list[Chunk]:
        """Close an open chunk if the stream has stopped delivering blocks."""
        if self._start is not None and self._last_arrival is not None \
                and now - self._last_arrival > self.cfg.chunk_end_gap_s:
            return self._close("gap")
        return []

    def flush(self) -> list[Chunk]:
        return self._close("flush")

    # -- helpers ----------------------------------------------------------
    def _close(self, reason: str) -> list[Chunk]:
        if self._start is None:
            return []
        audio = np.concatenate(self._blocks).astype(np.float32, copy=False)
        chunk = Chunk(self.stream, self._start, audio, self._voiced_s, reason)
        self._start = None
        self._blocks = []
        self._samples = 0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        if chunk.voiced_s + 1e-9 < self.cfg.min_voiced_s:
            return []
        return [chunk]


__all__ = ["Chunk", "Chunker", "rms", "BLOCK_SECONDS"]
