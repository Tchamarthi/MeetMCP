"""LiveSession: two streams in, filtered speaker-labelled lines out.

The same class runs live (capture threads call ``feed``; a timer calls
``tick``) and in replay/experiments (``sync=True`` with a simulated clock), so
the evaluated pipeline is exactly the deployed one.

Flow (paper Fig. 1)::

    Others blocks -> reference buffer + Chunker -----------------+
    Me blocks     -> Chunker -> (queued) -> EchoGate (at worker) -+-> one worker
                                                                    -> Whisper
                                                                    -> stage 1+2 filters
                                                                    -> Me: held, text echo removal
                                                                    -> sink(line)
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..config import Config
from .asr import Transcriber
from .chunker import Chunk, Chunker, rms
from .echo_gate import EchoGate, ReferenceBuffer
from .filters import remove_text_echo, stage1_drop, stage2_drop

log = logging.getLogger(__name__)

ME, OTHERS = "Me", "Others"


@dataclass
class SessionStats:
    chunks: dict = field(default_factory=lambda: {ME: 0, OTHERS: 0})
    echo_dropped_chunks: int = 0
    stage1_dropped: int = 0
    stage2_dropped: int = 0
    text_echo_dropped: int = 0
    text_echo_trimmed: int = 0
    lines: dict = field(default_factory=lambda: {ME: 0, OTHERS: 0})
    dropped_queue_full: int = 0


class LiveSession:
    def __init__(
        self,
        cfg: Config,
        transcriber: Transcriber,
        sink: Callable[[dict], None],
        *,
        clock: Callable[[], float] = time.time,
        sync: bool = False,
        echo_gate: bool = True,
        text_echo: bool = True,
        hallucination_filter: bool = True,
        prompt: str | None = None,
        on_segment: Callable[[dict], None] | None = None,
    ):
        self.cfg = cfg
        self.asr = transcriber
        self.sink = sink
        self.clock = clock
        self.sync = sync
        self.use_echo_gate = echo_gate
        self.use_text_echo = text_echo
        self.use_filter = hallucination_filter
        self.prompt = prompt
        self.on_segment = on_segment  # experiment hook: every raw segment + verdict
        self.stats = SessionStats()

        self.ref = ReferenceBuffer(cfg.reference_buffer_s)
        self.gate = EchoGate(cfg, self.ref)
        self.chunkers = {ME: Chunker(ME, cfg), OTHERS: Chunker(OTHERS, cfg)}

        self._lock = threading.RLock()
        self._queue: queue.Queue[Chunk | None] = queue.Queue(maxsize=cfg.queue_max_chunks)
        self._pending_others: list[float] = []      # start times of queued/in-flight Others chunks
        self._busy: dict[str, bool] = {ME: False, OTHERS: False}
        self._queued: dict[str, int] = {ME: 0, OTHERS: 0}
        self._held_me: list[dict] = []
        self._recent_others: deque[dict] = deque(maxlen=200)
        self.last_line_t: float | None = None
        self.last_voice: dict[str, float | None] = {ME: None, OTHERS: None}
        self._worker: threading.Thread | None = None
        if not sync:
            self._worker = threading.Thread(target=self._run_worker, name="meetmcp-asr", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def feed(self, stream: str, t: float, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float32)
        with self._lock:
            if stream == OTHERS:
                self.ref.write(t, block)
            if rms(block) >= self.cfg.energy_threshold:
                self.last_voice[stream] = t + len(block) / 16000
            chunks = self.chunkers[stream].feed(t, block, arrival=self.clock())
        for c in chunks:
            self._submit(c)

    def tick(self) -> None:
        now = self.clock()
        with self._lock:
            chunks = []
            for ch in self.chunkers.values():
                chunks += ch.tick(now)
        for c in chunks:
            self._submit(c)
        self._release_held(now)

    def flush(self) -> None:
        """Close open chunks, transcribe everything queued, release held lines."""
        with self._lock:
            chunks = self.chunkers[OTHERS].flush() + self.chunkers[ME].flush()
        for c in chunks:
            self._submit(c)
        if not self.sync:
            self._queue.join()
        self._release_held(float("inf"), force=True)

    def close(self) -> None:
        self.flush()
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=30)

    # ------------------------------------------------------------------
    # Activity (for end-of-question detection)
    # ------------------------------------------------------------------
    def activity(self) -> dict:
        with self._lock:
            return {
                "last_voice": dict(self.last_voice),
                "others_buffered": self.chunkers[OTHERS].buffered,
                "others_queued": self._queued[OTHERS],
                "others_transcribing": self._busy[OTHERS],
                "me_buffered": self.chunkers[ME].buffered,
                "me_queued": self._queued[ME],
                "me_transcribing": self._busy[ME],
                "held_me_lines": len(self._held_me),
                "last_line_t": self.last_line_t,
                "queue_size": self._queue.qsize(),
            }

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def _submit(self, chunk: Chunk) -> None:
        with self._lock:
            self.stats.chunks[chunk.stream] += 1
            if chunk.stream == OTHERS:
                self._pending_others.append(chunk.start)
            self._queued[chunk.stream] += 1
        if self.sync:
            self._process(chunk)
            return
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Bounded memory: drop the oldest queued chunk rather than grow.
            try:
                old = self._queue.get_nowait()
                self._queue.task_done()
                if old is not None:
                    self._finish_chunk(old)
                    self.stats.dropped_queue_full += 1
            except queue.Empty:
                pass
            self._queue.put_nowait(chunk)

    def _run_worker(self) -> None:
        while True:
            chunk = self._queue.get()
            try:
                if chunk is None:
                    return
                self._process(chunk)
            except Exception:  # keep the recorder alive on a bad chunk
                log.exception("chunk processing failed")
                if chunk is not None:
                    self._finish_chunk(chunk)
            finally:
                self._queue.task_done()

    def _finish_chunk(self, chunk: Chunk) -> None:
        with self._lock:
            self._queued[chunk.stream] = max(0, self._queued[chunk.stream] - 1)
            self._busy[chunk.stream] = False
            if chunk.stream == OTHERS:
                try:
                    self._pending_others.remove(chunk.start)
                except ValueError:
                    pass

    def _process(self, chunk: Chunk) -> None:
        with self._lock:
            self._busy[chunk.stream] = True
        try:
            if chunk.stream == ME and self.use_echo_gate:
                res = self.gate.process(chunk)
                if res.chunk is None:
                    self.stats.echo_dropped_chunks += 1
                    return
                chunk = res.chunk

            segs = self.asr.transcribe(chunk.audio, prompt=self.prompt)
            for s in segs:
                reason = None
                if self.use_filter:
                    reason = stage1_drop(s, self.cfg)
                    if reason:
                        self.stats.stage1_dropped += 1
                    else:
                        reason = stage2_drop(s["text"])
                        if reason:
                            self.stats.stage2_dropped += 1
                line = {
                    "t": round(chunk.start + s["start"], 3),
                    "end": round(chunk.start + max(s["end"], s["start"]), 3),
                    "speaker": chunk.stream,
                    "text": s["text"],
                }
                if self.on_segment:
                    self.on_segment({**line, **{k: s[k] for k in ("avg_logprob", "no_speech_prob",
                                                                    "compression_ratio")},
                                     "dropped": reason})
                if reason:
                    continue
                if chunk.stream == OTHERS:
                    with self._lock:
                        self._recent_others.append(line)
                    self._emit(line)
                else:
                    with self._lock:
                        self._held_me.append(line)
        finally:
            self._finish_chunk(chunk)
        self._release_held(self.clock())

    # ------------------------------------------------------------------
    # Me lines wait until all Others audio up to their end is transcribed
    # ------------------------------------------------------------------
    def _others_pending_before(self, t_end: float) -> bool:
        open_start = self.chunkers[OTHERS].open_start
        if open_start is not None and open_start < t_end:
            return True
        return any(s < t_end for s in self._pending_others)

    def _release_held(self, now: float, force: bool = False) -> None:
        ready: list[dict] = []
        with self._lock:
            keep = []
            for line in sorted(self._held_me, key=lambda l: l["t"]):
                waited_long = now - line["end"] > 30.0
                if force or waited_long or (
                    not self._others_pending_before(line["end"])
                    and now >= line["end"] + self.cfg.mixer_latency_s + 0.1
                ):
                    ready.append(line)
                else:
                    keep.append(line)
            self._held_me = keep
            others = list(self._recent_others)
        w = self.cfg.text_echo_window_s
        for line in ready:
            if self.use_text_echo:
                near = [o["text"] for o in others
                        if o["end"] >= line["t"] - w and o["t"] <= line["end"] + w]
                cleaned = remove_text_echo(line["text"], near, self.cfg)
                if cleaned is None:
                    self.stats.text_echo_dropped += 1
                    continue
                if cleaned != line["text"]:
                    self.stats.text_echo_trimmed += 1
                    line = {**line, "text": cleaned}
            self._emit(line)

    def _emit(self, line: dict) -> None:
        with self._lock:
            self.stats.lines[line["speaker"]] += 1
            self.last_line_t = max(self.last_line_t or 0.0, line["end"])
        self.sink(line)
