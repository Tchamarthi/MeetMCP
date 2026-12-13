"""Platform selection for the two capture streams.

    Me     -> MicrophoneSource (PortAudio; same code on every OS)
    Others -> WindowsLoopbackSource (WASAPI loopback, all outputs)   on Windows
              MacSystemAudioSource  (Core Audio process tap)         on macOS 14.2+
"""

from __future__ import annotations

import sys

from .base import CaptureSource


def system_audio_source(latency: float = 0.25) -> CaptureSource:
    if sys.platform == "win32":
        from .windows import WindowsLoopbackSource

        return WindowsLoopbackSource(latency=latency)
    if sys.platform == "darwin":
        from .macos import MacSystemAudioSource

        return MacSystemAudioSource(latency=latency)
    raise RuntimeError(f"system-audio capture is not implemented for {sys.platform}")


def microphone_source(device=None) -> CaptureSource:
    from .microphone import MicrophoneSource

    return MicrophoneSource(device)


def print_devices() -> None:
    """CLI: show the devices MeetMCP would use."""
    import sounddevice as sd

    print("Input devices (Me):")
    default_in = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "*" if i == default_in else " "
            print(f"  {mark} [{i}] {d['name']} ({int(d['default_samplerate'])} Hz)")
    print("\nSystem audio (Others):")
    try:
        src = system_audio_source()
        for name in src.devices:
            print(f"    {name}")
    except Exception as e:
        print(f"    unavailable: {e}")
