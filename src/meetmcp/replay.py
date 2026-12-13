"""Replay recorded audio through the live pipeline (paper V-B, "LiveSession").

Recordings are fed in 100 ms blocks, as live audio would arrive. Two modes:

* ``--realtime``: wall-clock pacing with the asynchronous worker, as deployed;
  each line gets ``written`` (time it was emitted) for latency measurement.
* default (fast): simulated clock, synchronous transcription; same chunking,
  echo gate and filters, as fast as the CPU allows.

    meetmcp-replay --others others.wav [--me me.wav] --out lines.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import BLOCK_SAMPLES, SAMPLE_RATE, Config
from .pipeline.session import ME, OTHERS, LiveSession


def load_audio(path: str | Path, offset_s: float = 0.0, duration_s: float | None = None) -> np.ndarray:
    import soundfile as sf
    import soxr

    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        f.seek(int(offset_s * sr))
        frames = -1 if duration_s is None else int(duration_s * sr)
        x = f.read(frames, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = soxr.resample(x, sr, SAMPLE_RATE)
    return x.astype(np.float32)


class SimClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def replay(
    others: np.ndarray | None,
    me: np.ndarray | None,
    cfg: Config,
    transcriber,
    *,
    realtime: bool = False,
    t0: float | None = None,
    loopback_gaps: bool = True,
    **session_kwargs,
) -> tuple[list[dict], LiveSession]:
    """Run two aligned streams through a LiveSession; return emitted lines.

    ``loopback_gaps``: drop all-zero Others blocks, imitating loopback capture,
    which delivers nothing while the output is silent.
    """
    lines: list[dict] = []
    n = max(len(others) if others is not None else 0, len(me) if me is not None else 0)
    nblocks = (n + BLOCK_SAMPLES - 1) // BLOCK_SAMPLES

    if realtime:
        clock = time.time
        start = time.time() if t0 is None else t0
    else:
        clock = SimClock(0.0 if t0 is None else t0)
        start = clock.t

    def sink(line: dict) -> None:
        lines.append({**line, "written": clock()})

    session = LiveSession(cfg, transcriber, sink, clock=clock, sync=not realtime, **session_kwargs)

    def block(x: np.ndarray | None, i: int) -> np.ndarray | None:
        if x is None:
            return None
        b = x[i * BLOCK_SAMPLES:(i + 1) * BLOCK_SAMPLES]
        if len(b) < BLOCK_SAMPLES:
            b = np.pad(b, (0, BLOCK_SAMPLES - len(b)))
        return b

    for i in range(nblocks):
        t = start + i * BLOCK_SAMPLES / SAMPLE_RATE
        if realtime:
            delay = t + BLOCK_SAMPLES / SAMPLE_RATE - time.time()
            if delay > 0:
                time.sleep(delay)
        else:
            clock.t = t + BLOCK_SAMPLES / SAMPLE_RATE
        bo = block(others, i)
        if bo is not None and not (loopback_gaps and not np.any(bo)):
            session.feed(OTHERS, t, bo)
        bm = block(me, i)
        if bm is not None:
            session.feed(ME, t, bm)
        session.tick()

    if not realtime:
        clock.t += 1.0
        session.tick()
    session.close()
    return lines, session


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay audio files through the MeetMCP pipeline")
    ap.add_argument("--others", help="speaker-side audio (remote participants)")
    ap.add_argument("--me", help="microphone-side audio (the user)")
    ap.add_argument("--out", help="output JSONL (default: stdout as transcript lines)")
    ap.add_argument("--model", help="Whisper model (default from config: base.en)")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--no-echo-gate", action="store_true")
    ap.add_argument("--no-text-echo", action="store_true")
    ap.add_argument("--no-filter", action="store_true")
    a = ap.parse_args(argv)
    if not a.others and not a.me:
        ap.error("give --others and/or --me")

    cfg = Config.load()
    if a.model:
        cfg.whisper_model = a.model
    from .pipeline.asr import load_transcriber

    asr = load_transcriber(cfg)
    others = load_audio(a.others, a.offset, a.duration) if a.others else None
    me = load_audio(a.me, a.offset, a.duration) if a.me else None
    t_start = time.perf_counter()
    lines, session = replay(others, me, cfg, asr, realtime=a.realtime,
                            echo_gate=not a.no_echo_gate, text_echo=not a.no_text_echo,
                            hallucination_filter=not a.no_filter)
    elapsed = time.perf_counter() - t_start
    audio_s = max(len(x) for x in (others, me) if x is not None) / SAMPLE_RATE

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for l in lines:
                f.write(json.dumps(l) + "\n")
    else:
        for l in sorted(lines, key=lambda l: l["t"]):
            m, s = divmod(int(l["t"]), 60)
            print(f"[{m // 60:02d}:{m % 60:02d}:{s:02d}] {l['speaker']}: {l['text']}")
    print(f"\n{len(lines)} lines, {audio_s:.0f} s audio in {elapsed:.1f} s "
          f"(RTF {elapsed / audio_s:.2f}); stats: {session.stats.__dict__}", file=sys.stderr)


if __name__ == "__main__":
    main()
