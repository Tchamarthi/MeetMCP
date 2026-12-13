"""On-device speech recognition (paper IV-D).

The default backend is OpenAI Whisper on the CPU in fp32 with greedy decoding
(temperature 0, no fallback) and without conditioning on previous text, so an
error in one chunk cannot propagate to the next. Whisper's own skip rules are
disabled here; segments are filtered afterwards by ``filters.stage1_drop`` so
that every decision is visible and measurable.
"""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from ..config import Config


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, prompt: str | None = None) -> list[dict]:
        """Return segments with keys start, end (s, relative), text,
        avg_logprob, no_speech_prob, compression_ratio."""
        ...


class WhisperTranscriber:
    def __init__(self, cfg: Config, device: str = "cpu"):
        import whisper  # deferred: heavy import

        self.cfg = cfg
        self.model = whisper.load_model(cfg.whisper_model, device=device)
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, prompt: str | None = None) -> list[dict]:
        with self._lock:
            result = self.model.transcribe(
                audio.astype(np.float32, copy=False),
                language=self.cfg.language,
                temperature=0.0,
                condition_on_previous_text=False,
                fp16=False,
                compression_ratio_threshold=None,
                logprob_threshold=None,
                no_speech_threshold=None,
                initial_prompt=prompt,
                verbose=None,
            )
        segs = []
        for s in result.get("segments", []):
            text = s.get("text", "").strip()
            if not text:
                continue
            segs.append({
                "start": float(s["start"]),
                "end": float(s["end"]),
                "text": text,
                "avg_logprob": float(s.get("avg_logprob", 0.0)),
                "no_speech_prob": float(s.get("no_speech_prob", 0.0)),
                "compression_ratio": float(s.get("compression_ratio", 0.0)),
            })
        return segs


def load_transcriber(cfg: Config) -> Transcriber:
    return WhisperTranscriber(cfg)
