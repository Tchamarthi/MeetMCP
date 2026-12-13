"""macOS system-audio ("Others") capture via the Swift Core Audio tap helper.

The helper (native/macos/SystemAudioTap.swift, built by native/macos/build.sh)
taps every process's output and writes float32 16 kHz mono to stdout. A Core
Audio tap delivers digital silence while nothing plays; to match WASAPI
loopback semantics (no data while silent) all-zero blocks are dropped here,
so the chunker and mixer behave identically on both platforms.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from ..config import BLOCK_SAMPLES
from .base import BlockCallback, CaptureSource, LoopbackMixer

log = logging.getLogger(__name__)


def helper_path() -> Path:
    env = os.environ.get("MEETMCP_MAC_HELPER")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "bin" / "meetmcp-systemaudio"


class MacSystemAudioSource(CaptureSource):
    name = "coreaudio-tap"

    def __init__(self, latency: float = 0.25):
        self.helper = helper_path()
        if not self.helper.exists():
            raise RuntimeError(
                f"macOS audio helper not found at {self.helper}; run native/macos/build.sh")
        self.latency = latency
        self.devices = ["all processes (Core Audio tap)"]
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._err_thread: threading.Thread | None = None
        self._mixer: LoopbackMixer | None = None
        self._stopping = False

    def start(self, callback: BlockCallback) -> None:
        self._mixer = LoopbackMixer(callback, latency=self.latency)
        self._mixer.start()
        self._proc = subprocess.Popen(
            [str(self.helper)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, bufsize=0,
        )
        self._thread = threading.Thread(target=self._read, daemon=True, name="meetmcp-tap")
        self._thread.start()
        self._err_thread = threading.Thread(target=self._read_err, daemon=True, name="meetmcp-tap-err")
        self._err_thread.start()

    def _read_err(self) -> None:
        assert self._proc and self._proc.stderr
        for raw in self._proc.stderr:
            log.info("tap helper: %s", raw.decode(errors="replace").strip())

    def _read(self) -> None:
        assert self._proc and self._proc.stdout
        nbytes = BLOCK_SAMPLES * 4
        buf = b""
        out = self._proc.stdout
        while True:
            data = out.read(nbytes - len(buf))
            if not data:
                break
            buf += data
            if len(buf) < nbytes:
                continue
            block = np.frombuffer(buf, dtype="<f4").copy()
            buf = b""
            if not np.any(block):
                continue  # digital silence: behave like loopback (no data)
            self._mixer.push("system", block, time.time())
        if not self._stopping:
            log.warning("macOS audio helper exited (code %s)", self._proc.poll())

    def stop(self) -> None:
        self._stopping = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)
        if self._mixer:
            self._mixer.stop()
