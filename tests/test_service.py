"""Tests for the tool logic (storage, questions, wait states, safeguards)."""

from __future__ import annotations

import json
import os
import time

import pytest


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv("MEETMCP_HOME", str(tmp_path))
    from meetmcp.config import Config
    from meetmcp.service import MeetingService

    return MeetingService(Config())


def make_meeting(lines, status="recording", activity=None, title="Standup"):
    from meetmcp.store import TranscriptWriter, create_meeting, set_current, write_json_atomic

    m = create_meeting(title)
    now = time.time()
    m.update_meta(status=status, started=now - 600, pid=os.getpid())
    w = TranscriptWriter(m.transcript_path)
    for l in lines:
        w.write(l)
    w.close()
    if status == "recording":
        set_current(m.id)
    if activity is not None:
        write_json_atomic(m.activity_path, activity)
    return m


def L(t, speaker, text):
    return {"t": t, "end": t + 2, "speaker": speaker, "text": text}


def test_is_question():
    from meetmcp.service import is_question

    assert is_question("How long would it take to add retry logic")
    assert is_question("so, any idea where that lives?")
    assert not is_question("We shipped it yesterday.")
    assert not is_question("are going to be using read because we'll be using", sentence_start=False)
    assert not is_question("Is what we decided last week.")


def test_mid_sentence_line_not_flagged_as_question(svc):
    """Regression from live trial 2: a continuation line starting with 'are'."""
    now = time.time()
    make_meeting([
        L(now - 30, "Others", "Can you see the access tokens page?"),
        L(now - 20, "Others", "So it has three type of tokens we"),
        L(now - 17, "Others", "are going to be using read because we'll be using"),
        L(now - 14, "Others", "the read operation mainly."),
    ])
    out = svc.get_last_question()
    assert "Question" in out and "access tokens page?" in out.split("--- speaker's whole turn ---")[0]


def test_last_question_returns_whole_turn(svc):
    now = time.time()
    make_meeting([
        L(now - 60, "Others", "We had an outage in payments last week."),
        L(now - 57, "Others", "The client timed out twice."),
        L(now - 54, "Others", "How long would it take to add retry logic?"),
        L(now - 40, "Me", "Let me check."),
    ])
    out = svc.get_last_question()
    assert "Question" in out and "retry logic" in out
    turn = out.split("--- speaker's whole turn ---")[1].split("--- context before ---")[0]
    assert "outage" in turn and "timed out" in turn
    assert "Glossary" in out


def test_transcript_last_minutes(svc):
    now = time.time()
    make_meeting([L(now - 900, "Others", "old line"), L(now - 30, "Others", "new line")])
    out = svc.get_transcript(minutes=5)
    assert "new line" in out and "old line" not in out
    assert "] Others: new line" in out


def test_wait_for_question_done(svc):
    now = time.time()
    make_meeting([L(now - 5, "Others", "What is the status?")], activity={
        "updated": now, "recording": True, "last_voice": {"Others": now - 3.0, "Me": None},
        "others_buffered": False, "others_queued": 0, "others_transcribing": False})
    out = svc.wait_for_question(timeout_s=1)
    assert out.startswith("state: done") and "What is the status?" in out


def test_wait_for_question_talking_times_out(svc):
    now = time.time()
    make_meeting([], activity={
        "updated": now + 100, "recording": True, "last_voice": {"Others": now + 100, "Me": None},
        "others_buffered": True, "others_queued": 0, "others_transcribing": False})
    out = svc.wait_for_question(timeout_s=0.3, poll_s=0.05)
    assert out.startswith("state: talking")


def test_wait_for_question_no_recorder(svc):
    now = time.time()
    make_meeting([], activity={"updated": now - 30, "recording": True, "last_voice": {}})
    assert svc.wait_for_question(timeout_s=0.2).startswith("state: no recorder")


def test_crashed_recorder_detected(svc):
    m = make_meeting([])
    m.update_meta(pid=999_999_9)
    out = svc.meeting_status()
    assert "stopped unexpectedly" in out
    assert m.meta()["status"] == "crashed"


def test_auto_stop_warning(svc):
    m = make_meeting([], status="stopped")
    m.update_meta(stop_reason="auto_stop_no_speech", last_speech=time.time() - 1000)
    assert "stopped automatically" in svc.get_transcript()


def test_long_recording_warning(svc):
    m = make_meeting([])
    m.update_meta(started=time.time() - 5 * 3600)
    assert "forgotten" in svc.meeting_status()


def test_notes_and_rename(svc):
    make_meeting([])
    assert "Saved action" in svc.add_note("Draft retry ticket", "action")
    assert "ACTION: Draft retry ticket" in svc.get_meeting_notes()
    assert "Sprint review" in svc.rename_meeting("Sprint review", "2026-12-09")
    assert "Sprint review" in svc.list_meetings()


def test_glossary_returned(svc):
    from meetmcp.store import glossary_path

    make_meeting([L(time.time() - 10, "Others", "ask cooper netties")])
    with glossary_path().open("a") as f:
        f.write("Kubernetes: cooper netties, cube nets\n")
    assert "Kubernetes: cooper netties, cube nets" in svc.get_transcript()


def test_partial_last_line_tolerated(svc):
    m = make_meeting([L(time.time() - 10, "Others", "complete line")])
    with m.transcript_path.open("a") as f:
        f.write('{"t": 1, "speaker": "Oth')
    assert "complete line" in svc.get_transcript()
