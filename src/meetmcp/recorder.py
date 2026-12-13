"""Background recorder process (paper IV-G, IV-H).

Runs detached from any agent session so a recording survives when the agent
restarts. Stopped gracefully through a ``stop`` file checked every 0.25 s, so
the last audio is still transcribed. Writes the activity file every 0.5 s and
stops itself after 15 minutes without transcribed speech.

    python -m meetmcp.recorder <meeting-id> [--save-audio]
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

from .config import SAMPLE_RATE, Config
from .paths import IS_WINDOWS
from .pipeline.session import ME, OTHERS, LiveSession
from .store import (Meeting, TranscriptWriter, get_current, get_meeting, load_vocabulary_prompt,
                    set_current, write_json_atomic)

log = logging.getLogger("meetmcp.recorder")


class AlignedWav:
    """16-bit WAV whose sample positions follow wall-clock time from ``t0``.

    Gaps (silent loopback) are written as zeros, so both streams stay
    time-aligned and can be replayed through the same pipeline later.
    """

    def __init__(self, path, t0: float):
        import soundfile as sf

        self.t0 = t0
        self.pos = 0
        self._f = sf.SoundFile(str(path), "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
        self._lock = threading.Lock()

    def write(self, t: float, block: np.ndarray) -> None:
        idx = int(round((t - self.t0) * SAMPLE_RATE))
        with self._lock:
            if idx > self.pos:
                gap = idx - self.pos
                while gap > 0:
                    k = min(gap, SAMPLE_RATE * 10)
                    self._f.write(np.zeros(k, dtype=np.float32))
                    gap -= k
                self.pos = idx
            elif idx < self.pos:
                block = block[self.pos - idx:]
            if block.size:
                self._f.write(block)
                self.pos += block.size

    def close(self) -> None:
        with self._lock:
            self._f.close()


def should_auto_stop(now: float, last_line_t: float | None, started: float, cfg: Config) -> bool:
    """Forgotten-recording safeguard: stop after ``auto_stop_silence_s`` without a
    transcribed line. Based on transcript lines, not signal level, so background
    noise cannot keep a recording alive."""
    return now - (last_line_t or started) >= cfg.auto_stop_silence_s


def spawn_recorder(meeting: Meeting, save_audio: bool = False) -> int:
    """Start the recorder as a detached background process; return its PID."""
    args = [sys.executable, "-m", "meetmcp.recorder", meeting.id]
    if save_audio:
        args.append("--save-audio")
    logf = open(meeting.log_path, "ab")
    kwargs: dict = dict(stdin=subprocess.DEVNULL, stdout=logf, stderr=logf, close_fds=True,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if IS_WINDOWS:
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, **kwargs)
    logf.close()
    return proc.pid


def run(meeting: Meeting, save_audio: bool) -> str:
    cfg = Config.load()
    started = time.time()
    meeting.update_meta(status="loading", pid=os.getpid(), platform=sys.platform,
                        model=cfg.whisper_model, save_audio=save_audio)
    stop_reason = {"value": None}

    def request_stop(reason: str) -> None:
        if stop_reason["value"] is None:
            stop_reason["value"] = reason

    def on_signal(signum, _frame):
        request_stop("signal")

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, on_signal)
        except (ValueError, OSError):
            pass

    from .pipeline.asr import load_transcriber
    from .capture import microphone_source, system_audio_source

    transcriber = load_transcriber(cfg)
    writer = TranscriptWriter(meeting.transcript_path)
    recent: deque = deque(maxlen=cfg.recent_lines_max)

    def sink(line: dict) -> None:
        writer.write(line)
        recent.append(line)

    prompt = load_vocabulary_prompt() if cfg.use_vocabulary_prompt else None
    session = LiveSession(cfg, transcriber, sink, prompt=prompt)

    wavs: dict[str, AlignedWav] = {}
    t0 = time.time()
    if save_audio:
        wavs[ME] = AlignedWav(meeting.dir / "audio_me.wav", t0)
        wavs[OTHERS] = AlignedWav(meeting.dir / "audio_others.wav", t0)

    def feeder(stream: str):
        def cb(t: float, block: np.ndarray) -> None:
            if stream in wavs:
                wavs[stream].write(t, block)
            session.feed(stream, t, block)
        return cb

    sources = []
    devices: dict[str, list[str]] = {}
    errors = []
    for stream, make in ((OTHERS, system_audio_source), (ME, microphone_source)):
        try:
            src = make()
            src.start(feeder(stream))
            sources.append(src)
            devices[stream] = list(src.devices)
        except Exception as e:
            log.exception("cannot open %s capture", stream)
            errors.append(f"{stream}: {e}")
    if not sources:
        meeting.update_meta(status="failed", error="; ".join(errors), ended=time.time())
        return "capture_failed"

    meeting.update_meta(status="recording", started=t0, devices=devices,
                        capture_errors=errors or None)
    log.info("recording %s (devices: %s)", meeting.id, devices)

    next_activity = 0.0
    try:
        while stop_reason["value"] is None:
            time.sleep(cfg.stop_poll_s)
            now = time.time()
            if meeting.stop_path.exists():
                request_stop("user")
                break
            session.tick()
            if should_auto_stop(now, session.last_line_t, t0, cfg):
                request_stop("auto_stop_no_speech")
                break
            if now >= next_activity:
                next_activity = now + cfg.activity_interval_s
                write_json_atomic(meeting.activity_path, {
                    "updated": now, "recording": True, "started": t0, **session.activity()})
    finally:
        for src in sources:
            try:
                src.stop()
            except Exception:
                log.exception("stopping capture failed")
        session.close()
        writer.close()
        for w in wavs.values():
            w.close()
        reason = stop_reason["value"] or "error"
        end = time.time()
        meeting.update_meta(status="stopped", ended=end, stop_reason=reason,
                            last_speech=session.last_line_t, stats=session.stats.__dict__)
        write_json_atomic(meeting.activity_path, {
            "updated": end, "recording": False, "started": t0, **session.activity()})
        try:
            meeting.stop_path.unlink()
        except FileNotFoundError:
            pass
        cur = get_current()
        if cur is not None and cur.id == meeting.id:
            set_current(None)
        log.info("stopped %s: %s", meeting.id, reason)
    return reason


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MeetMCP background recorder")
    ap.add_argument("meeting_id")
    ap.add_argument("--save-audio", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    meeting = get_meeting(a.meeting_id)
    if meeting is None:
        sys.exit(f"unknown meeting {a.meeting_id}")
    try:
        run(meeting, a.save_audio)
    except Exception as e:
        log.exception("recorder crashed")
        meeting.update_meta(status="crashed", error=str(e), ended=time.time())
        cur = get_current()
        if cur is not None and cur.id == meeting.id:
            set_current(None)
        raise


if __name__ == "__main__":
    main()
