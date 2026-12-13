"""Pipeline parameters (paper, Table II). All are defaults and can be overridden.

Overrides are read from ``<MEETMCP_HOME>/config.json`` (flat keys matching the
field names below), so a user can tune the pipeline without touching code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SAMPLE_RATE = 16_000
BLOCK_SECONDS = 0.1
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_SECONDS)  # 1600


@dataclass
class Config:
    # Chunking (IV-B)
    energy_threshold: float = 0.005      # RMS
    chunk_min_s: float = 2.0
    chunk_max_s: float = 10.0
    chunk_end_silence_s: float = 0.7
    chunk_end_gap_s: float = 0.3         # loopback pause that closes a chunk
    preroll_blocks: int = 3
    min_voiced_s: float = 0.3

    # Loopback mixer (IV-A)
    mixer_latency_s: float = 0.25

    # Echo gate (IV-C)
    echo_frame_s: float = 0.03
    echo_window_frames: int = 33
    echo_corr_threshold: float = 0.5
    echo_lag_frames: int = 10
    echo_min_run_s: float = 0.3
    echo_dilate_frames: int = 3
    echo_min_own_s: float = 0.3
    echo_gain: float = 0.15
    reference_buffer_s: float = 90.0
    text_echo_window_s: float = 3.0
    text_echo_min_chars: int = 8
    text_echo_min_words_left: int = 3

    # Speech recognition (IV-D)
    whisper_model: str = "base.en"
    language: str = "en"
    use_vocabulary_prompt: bool = True
    compression_ratio_max: float = 2.4
    logprob_min: float = -1.0
    no_speech_max: float = 0.6

    # End-of-question detection (IV-F)
    question_quiet_s: float = 2.5
    activity_interval_s: float = 0.5
    activity_stale_s: float = 5.0
    question_context_s: float = 60.0
    question_timeout_s: float = 45.0

    # Recorder / safeguards (IV-G, IV-H)
    stop_poll_s: float = 0.25
    auto_stop_silence_s: float = 15 * 60
    long_recording_warn_s: float = 4 * 3600
    recent_lines_max: int = 2000
    queue_max_chunks: int = 64

    @classmethod
    def load(cls, home: Path | None = None) -> "Config":
        cfg = cls()
        if home is None:
            from .paths import data_home

            home = data_home()
        path = home / "config.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return cfg
            known = {f.name: f.type for f in fields(cls)}
            for key, value in data.items():
                if key in known:
                    setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
