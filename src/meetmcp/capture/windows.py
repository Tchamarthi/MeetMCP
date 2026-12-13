"""Windows system-audio ("Others") capture: WASAPI loopback of every output device.

Uses the ``soundcard`` package, which opens WASAPI in loopback mode. The call
may play on a device other than the default (e.g. laptop speakers while a
monitor is the default), so every output device is opened and mixed on a
shared wall clock; devices that cannot be opened are skipped. Loopback
delivers no data while a device is silent, and the mixer preserves those gaps.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time

import numpy as np

from .base import BlockCallback, CaptureSource, LoopbackMixer, Resampler

log = logging.getLogger(__name__)

_RATE = 48_000


def _co_initialize() -> None:
    try:
        ctypes.windll.ole32.CoInitializeEx(None, 0)  # type: ignore[attr-defined]
    except Exception:
        pass


class WindowsLoopbackSource(CaptureSource):
    name = "wasapi-loopback"

    def __init__(self, latency: float = 0.25):
        import soundcard as sc

        self._sc = sc
        self.latency = latency
        self._targets = []
        for spk in sc.all_speakers():
            try:
                mic = sc.get_microphone(spk.id, include_loopback=True)
                self._targets.append((spk.name, mic))
            except Exception as e:  # skip devices that cannot be opened
                log.warning("skipping output %s: %s", spk.name, e)
        if not self._targets:
            raise RuntimeError("no output device could be opened for loopback capture")
        self.devices = [n for n, _ in self._targets]
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._mixer: LoopbackMixer | None = None

    def start(self, callback: BlockCallback) -> None:
        self._mixer = LoopbackMixer(callback, latency=self.latency)
        self._mixer.start()
        for name, mic in self._targets:
            t = threading.Thread(target=self._capture, args=(name, mic), daemon=True,
                                 name=f"meetmcp-loopback-{name[:20]}")
            t.start()
            self._threads.append(t)

    def _capture(self, name: str, mic) -> None:
        _co_initialize()
        try:
            channels = max(1, min(2, getattr(mic, "channels", 2)))
            resample = Resampler(_RATE, channels)
            with mic.recorder(samplerate=_RATE, channels=channels, blocksize=_RATE // 100) as rec:
                while not self._stop.is_set():
                    data = rec.record(numframes=None)  # whatever is available; empty if silent
                    if data is None or len(data) == 0:
                        time.sleep(0.01)
                        continue
                    self._mixer.push(name, resample(np.asarray(data)), time.time())
        except Exception as e:
            log.warning("loopback capture of %s stopped: %s", name, e)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        if self._mixer:
            self._mixer.stop()
