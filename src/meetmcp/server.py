"""MCP server: exposes the live meeting to any MCP-capable agent over stdio.

Register it with your agent, e.g. for Claude Code:

    claude mcp add meetmcp -- /path/to/venv/bin/meetmcp-server
"""

from __future__ import annotations

from typing import Literal, Optional

try:  # MCP Python SDK 2.x (sync tools run on a worker thread)
    from mcp.server.mcpserver import MCPServer
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from .service import MeetingService

mcp = MCPServer("meetmcp")
svc = MeetingService()


@mcp.tool()
def start_listening(title: Optional[str] = None, save_audio: bool = False) -> str:
    """Start the background meeting recorder (microphone = Me, speaker output = Others).
    Audio is transcribed on this device; no audio is stored unless save_audio is true."""
    return svc.start_listening(title, save_audio)


@mcp.tool()
def stop_listening() -> str:
    """Stop the recorder and finalize the transcript (the last audio is still transcribed)."""
    return svc.stop_listening()


@mcp.tool()
def meeting_status() -> str:
    """Recording state, duration, last line and any warnings (crash, auto-stop, long recording)."""
    return svc.meeting_status()


@mcp.tool()
def list_meetings(limit: int = 20) -> str:
    """Recorded meetings, newest first, with titles, times and previews."""
    return svc.list_meetings(limit)


@mcp.tool()
def get_transcript(minutes: Optional[float] = None, meeting_id: Optional[str] = None) -> str:
    """Full transcript, or only the last N minutes. Lines are '[HH:MM:SS] Me|Others: text'.
    Defaults to the current (or most recent) meeting. Includes the glossary of misheard terms."""
    return svc.get_transcript(minutes, meeting_id)


@mcp.tool()
def get_last_question(meeting_id: Optional[str] = None) -> str:
    """Most recent question asked by others, with the speaker's whole turn and the minute before it."""
    return svc.get_last_question(meeting_id)


@mcp.tool()
def wait_for_question(timeout_s: float = 45.0) -> str:
    """Block until the current remote speaker has finished (2.5 s quiet and everything
    transcribed), then return their turn. States: waiting, talking, done, no recorder."""
    return svc.wait_for_question(timeout_s)


@mcp.tool()
def add_note(text: str, kind: Literal["note", "action", "decision", "question"] = "note",
             meeting_id: Optional[str] = None) -> str:
    """Save a note, action item, decision or open question to the meeting."""
    return svc.add_note(text, kind, meeting_id)


@mcp.tool()
def get_meeting_notes(meeting_id: Optional[str] = None) -> str:
    """All notes, actions, decisions and questions saved for a meeting."""
    return svc.get_meeting_notes(meeting_id)


@mcp.tool()
def rename_meeting(title: str, date: Optional[str] = None, meeting_id: Optional[str] = None) -> str:
    """Set a meeting's title, optionally with its date (ISO, e.g. 2026-12-09)."""
    return svc.rename_meeting(title, date, meeting_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
