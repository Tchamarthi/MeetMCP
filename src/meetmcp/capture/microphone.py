"""Microphone ("Me") capture via PortAudio (sounddevice): macOS, Windows, Linux."""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from .base import BlockCallback, BlockFramer, CaptureSource, Resampler

log = logging.getLogger(__name__)


class MicrophoneSource(CaptureSource):
    name = "microphone"

    def __init__(self, device: int | str | None = None):
        import sounddevice as sd

        self._sd = sd
        info = sd.query_devices(device, kind="input")
        self.device = device if device is not None else info["index"]
        self.rate = int(info["default_samplerate"])
        self.devices = [info["name"]]
        self._q: queue.Queue = queue.Queue(maxsize=200)
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self, callback: BlockCallback) -> None:
        resample = Resampler(self.rate, 1)
        framer = BlockFramer(callback)

        def on_audio(indata, frames, time_info, status):  # PortAudio thread: keep light
            if status:
                log.debug("mic status: %s", status)
            try:
                self._q.put_nowait((time.time(), indata[:, 0].copy()))
            except queue.Full:
                pass

        def pump():
            while not self._stop.is_set():
                try:
                    arrival, data = self._q.get(timeout=0.2)
                except queue.Empty:
                    continue
                framer.push(resample(data), arrival)

        self._thread = threading.Thread(target=pump, name="meetmcp-mic", daemon=True)
        self._thread.start()
        self._stream = self._sd.InputStream(
            device=self.device, channels=1, samplerate=self.rate,
            dtype="float32", blocksize=int(self.rate * 0.05), callback=on_audio,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
