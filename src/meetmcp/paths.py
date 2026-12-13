"""Cross-platform locations and process helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"


def data_home() -> Path:
    """Root folder for meetings, glossary and config (``MEETMCP_HOME`` overrides)."""
    env = os.environ.get("MEETMCP_HOME")
    if env:
        root = Path(env).expanduser()
    elif IS_WINDOWS:
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "MeetMCP"
    elif IS_MACOS:
        root = Path.home() / "Library" / "Application Support" / "MeetMCP"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "meetmcp"
    root.mkdir(parents=True, exist_ok=True)
    return root


def meetings_dir() -> Path:
    d = data_home() / "meetings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if IS_WINDOWS:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
