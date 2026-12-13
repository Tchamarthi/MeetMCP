"""Logic behind the ten MCP tools (paper Table I), independent of MCP itself."""

from __future__ import annotations

import re
import time
from datetime import datetime

from .config import Config
from .paths import pid_alive
from .store import (Meeting, all_meetings, create_meeting, fmt_clock, format_line, get_current,
                    get_meeting, glossary_path, glossary_text, set_current)

ACTIVE = ("starting", "loading", "recording")

_QWORDS = {"how", "what", "why", "when", "where", "who", "whom", "whose", "which",
           "can", "could", "would", "will", "is", "are", "was", "were", "do", "does",
           "did", "should", "shall", "have", "has", "may", "might", "any", "anyone"}
_QPHRASES = ("can you", "could you", "would you", "do you know", "do you think", "how long",
             "how much", "how many", "what about", "tell me", "any idea", "is it possible",
             "what's the status", "where are we", "walk me through", "explain")


def is_question(text: str, sentence_start: bool = True) -> bool:
    """Heuristic question test for one transcript line.

    A leading question word ("are", "how", ...) only counts when the line starts
    a sentence: chunk boundaries often split sentences, so a line such as
    "are going to be using read" may just continue the previous one.
    """
    t = text.strip().lower()
    if "?" in t:
        return True
    if any(p in t for p in _QPHRASES):
        return True
    if not sentence_start:
        return False
    first = re.findall(r"[a-z']+", t)[:1]
    return bool(first and first[0] in _QWORDS and len(t.split()) >= 3
                and not t.rstrip().endswith("."))


def starts_sentence(lines: list[dict], i: int, max_gap_s: float = 3.0) -> bool:
    """True unless line i continues an unfinished sentence of the same speaker."""
    if i == 0:
        return True
    prev, cur = lines[i - 1], lines[i]
    if prev["speaker"] != cur["speaker"] or cur["t"] - prev["end"] > max_gap_s:
        return True
    return prev["text"].rstrip().endswith((".", "?", "!"))


def _dur(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


class MeetingService:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config.load()

    # ------------------------------------------------------------------
    # Lookup and health
    # ------------------------------------------------------------------
    def resolve(self, meeting_id: str | None = None) -> Meeting | None:
        if meeting_id:
            m = get_meeting(meeting_id)
            if m is None:  # allow unique prefix / title match
                cands = [x for x in all_meetings()
                         if x.id.startswith(meeting_id)
                         or meeting_id.lower() in (x.meta().get("title") or "").lower()]
                m = cands[0] if cands else None
            return self.check_health(m) if m else None
        cur = get_current()
        if cur is not None:
            return self.check_health(cur)
        ms = all_meetings()
        return self.check_health(ms[0]) if ms else None

    def check_health(self, m: Meeting) -> Meeting:
        """Detect a recorder that died without finalizing (marks it crashed)."""
        meta = m.meta()
        if meta.get("status") in ACTIVE:
            pid = meta.get("pid")
            age = time.time() - (meta.get("created") or 0)
            dead = (pid and not pid_alive(pid)) or (not pid and age > 60)
            if dead:
                act = m.activity() or {}
                m.update_meta(status="crashed", ended=act.get("updated") or time.time(),
                              stop_reason="crashed")
                cur = get_current()
                if cur is not None and cur.id == m.id:
                    set_current(None)
        return m

    def recording(self) -> Meeting | None:
        cur = get_current()
        if cur is None:
            return None
        self.check_health(cur)
        return cur if cur.meta().get("status") in ACTIVE else None

    def warnings(self, m: Meeting) -> list[str]:
        meta = m.meta()
        out = []
        status = meta.get("status")
        now = time.time()
        if status == "crashed":
            out.append("The recorder stopped unexpectedly"
                       + (f" at {fmt_clock(meta['ended'])}" if meta.get("ended") else "")
                       + "; speech after that was not recorded.")
        if meta.get("stop_reason") == "auto_stop_no_speech":
            last = meta.get("last_speech")
            out.append("Recording stopped automatically after "
                       f"{int(self.cfg.auto_stop_silence_s // 60)} minutes without speech"
                       + (f" (last speech {fmt_clock(last)})" if last else "")
                       + "; anything said later was not recorded.")
        if status == "failed":
            out.append(f"Recording failed to start: {meta.get('error')}")
        if meta.get("capture_errors"):
            out.append("Capture problems: " + "; ".join(meta["capture_errors"]))
        if status == "recording" and meta.get("started"):
            running = now - meta["started"]
            if running >= self.cfg.long_recording_warn_s:
                out.append(f"This recording has been running for {_dur(running)}. "
                           "Was it forgotten? Ask the user whether to stop_listening.")
            act = m.activity()
            if act and now - act.get("updated", 0) > self.cfg.activity_stale_s:
                out.append("The recorder has not reported activity for "
                           f"{int(now - act['updated'])} s; it may be stalled.")
        return out

    def _header(self, m: Meeting) -> str:
        meta = m.meta()
        parts = [f"Meeting: {meta.get('title')} (id {m.id}), status: {meta.get('status')}"]
        if meta.get("started"):
            end = meta.get("ended") or time.time()
            parts.append(f"Started {datetime.fromtimestamp(meta['started']):%Y-%m-%d %H:%M}, "
                         f"duration {_dur(end - meta['started'])}")
        for w in self.warnings(m):
            parts.append(f"WARNING: {w}")
        return "\n".join(parts)

    def _glossary_block(self) -> str:
        return ("\n\nGlossary (correct term: typical mishearings). Apply a correction only "
                "where the context fits; quote the transcript as written:\n" + glossary_text())

    @staticmethod
    def _lines_text(lines: list[dict]) -> str:
        return "\n".join(format_line(l) for l in lines) if lines else "(no transcribed speech)"

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def start_listening(self, title: str | None = None, save_audio: bool = False,
                        wait_s: float = 45.0) -> str:
        from .recorder import spawn_recorder

        cur = self.recording()
        if cur is not None:
            return f"Already recording.\n{self._header(cur)}"
        m = create_meeting(title)
        set_current(m.id)
        pid = spawn_recorder(m, save_audio=save_audio)
        m.update_meta(pid=pid)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            status = m.meta().get("status")
            if status in ("recording", "failed", "crashed", "stopped"):
                break
            if not pid_alive(pid):
                self.check_health(m)
                break
            time.sleep(0.25)
        meta = m.meta()
        if meta.get("status") == "recording":
            devs = meta.get("devices", {})
            msg = (f"Recording started: {meta.get('title')} (id {m.id}).\n"
                   f"Me: {', '.join(devs.get('Me', ['-']))}\n"
                   f"Others: {', '.join(devs.get('Others', ['-']))}\n"
                   f"Audio saved: {'yes' if save_audio else 'no'}. "
                   "Remind participants that the call is being transcribed locally.")
            w = self.warnings(m)
            return msg + ("\n" + "\n".join(f"WARNING: {x}" for x in w) if w else "")
        if meta.get("status") in ("starting", "loading"):
            return (f"Recorder is starting (status {meta.get('status')}: loading the speech model). "
                    "Check meeting_status in a few seconds.")
        log_tail = ""
        try:
            log_tail = m.log_path.read_text(errors="replace")[-1500:]
        except OSError:
            pass
        return f"Recording did not start (status {meta.get('status')}).\n{self._header(m)}\n{log_tail}"

    def stop_listening(self, wait_s: float = 90.0) -> str:
        m = self.recording()
        if m is None:
            last = self.resolve()
            return "Not recording." + (f"\nLast meeting: {self._header(last)}" if last else "")
        m.stop_path.touch()
        deadline = time.time() + wait_s
        while time.time() < deadline:
            self.check_health(m)
            if m.meta().get("status") not in ACTIVE:
                break
            time.sleep(0.25)
        meta = m.meta()
        n = len(m.lines())
        if meta.get("status") in ACTIVE:
            return ("Stop requested; the recorder is still transcribing the last audio. "
                    "Check meeting_status shortly.")
        return (f"Recording stopped and transcript finalized.\n{self._header(m)}\n"
                f"{n} transcript lines. Use get_transcript / get_meeting_notes for the wrap-up.")

    def meeting_status(self) -> str:
        m = self.recording() or self.resolve()
        if m is None:
            return "Not recording. No meetings recorded yet."
        meta = m.meta()
        lines = m.lines()
        rec = meta.get("status") in ACTIVE
        out = [("Recording" if rec else "Not recording") + ".", self._header(m),
               f"Lines: {len(lines)}"]
        if lines:
            out.append("Last line: " + format_line(lines[-1]))
        act = m.activity()
        if rec and act:
            lv = act.get("last_voice", {})
            for s in ("Others", "Me"):
                if lv.get(s):
                    out.append(f"Last voice activity ({s}): {int(time.time() - lv[s])} s ago")
        return "\n".join(out)

    def list_meetings(self, limit: int = 20) -> str:
        ms = all_meetings()[: max(1, limit)]
        if not ms:
            return "No meetings recorded yet."
        rows = []
        for m in ms:
            self.check_health(m)
            meta = m.meta()
            lines = m.lines()
            start = meta.get("started") or meta.get("created")
            dur = _dur((meta.get("ended") or time.time()) - start) if meta.get("started") else "-"
            preview = " / ".join(l["text"] for l in lines[:2])[:120]
            rows.append(f"- {m.id} | {meta.get('title')} | "
                        f"{datetime.fromtimestamp(start):%Y-%m-%d %H:%M} | {dur} | "
                        f"{meta.get('status')} | {len(lines)} lines | {preview}")
        return "\n".join(rows)

    def get_transcript(self, minutes: float | None = None, meeting_id: str | None = None) -> str:
        m = self.resolve(meeting_id)
        if m is None:
            return "No meetings recorded yet."
        since = time.time() - minutes * 60 if minutes else None
        lines = m.lines(since=since)
        scope = f"last {minutes:g} minutes" if minutes else "full transcript"
        return (f"{self._header(m)}\n--- {scope} ---\n{self._lines_text(lines)}"
                + self._glossary_block())

    def get_last_question(self, meeting_id: str | None = None) -> str:
        m = self.resolve(meeting_id)
        if m is None:
            return "No meetings recorded yet."
        lines = m.lines()
        idx = next((i for i in range(len(lines) - 1, -1, -1)
                    if lines[i]["speaker"] == "Others"
                    and is_question(lines[i]["text"], starts_sentence(lines, i))), None)
        if idx is None:
            tail = lines[-15:]
            return (f"{self._header(m)}\nNo question by others found. Recent lines:\n"
                    f"{self._lines_text(tail)}" + self._glossary_block())
        # The whole turn: contiguous Others lines around the question.
        lo = idx
        while lo > 0 and lines[lo - 1]["speaker"] == "Others" and lines[lo]["t"] - lines[lo - 1]["end"] < 10:
            lo -= 1
        hi = idx
        while hi + 1 < len(lines) and lines[hi + 1]["speaker"] == "Others" \
                and lines[hi + 1]["t"] - lines[hi]["end"] < 10:
            hi += 1
        turn = lines[lo:hi + 1]
        ctx_from = turn[0]["t"] - self.cfg.question_context_s
        context = [l for l in lines[:lo] if l["end"] >= ctx_from]
        after = lines[hi + 1:]
        out = [self._header(m),
               f"Question ({fmt_clock(lines[idx]['t'])}): {lines[idx]['text']}",
               "--- speaker's whole turn ---", self._lines_text(turn),
               "--- context before ---", self._lines_text(context)]
        if after:
            out += ["--- said after the question ---", self._lines_text(after)]
        return "\n".join(out) + self._glossary_block()

    def wait_for_question(self, timeout_s: float | None = None, poll_s: float = 0.25) -> str:
        cfg = self.cfg
        timeout_s = cfg.question_timeout_s if timeout_s is None else timeout_s
        requested = time.time()
        deadline = requested + timeout_s
        m = self.recording()
        if m is None:
            return "state: no recorder\nNot recording; start_listening first or use get_last_question."
        state = "waiting"
        while True:
            now = time.time()
            act = m.activity()
            if act is None or now - act.get("updated", 0) > cfg.activity_stale_s or not act.get("recording"):
                self.check_health(m)
                state = "no recorder"
                break
            last = (act.get("last_voice") or {}).get("Others")
            busy = bool(act.get("others_buffered") or act.get("others_queued") or act.get("others_transcribing"))
            if last is None and not busy:
                state = "waiting"
            elif busy or now - last < cfg.question_quiet_s:
                state = "talking"
            else:
                state = "done"
                break
            if now >= deadline:
                break
            time.sleep(poll_s)
        lines = m.lines(since=requested - cfg.question_context_s)
        note = {
            "done": "The speaker has finished. Their turn (from one minute before the request):",
            "talking": f"Timed out after {timeout_s:g} s while others were still talking. Transcript so far:",
            "waiting": f"Nobody has spoken yet (timed out after {timeout_s:g} s).",
            "no recorder": "The recorder is not running or not responding.",
        }[state]
        return (f"state: {state}\n{self._header(m)}\n{note}\n{self._lines_text(lines)}"
                + self._glossary_block())

    def add_note(self, text: str, kind: str = "note", meeting_id: str | None = None) -> str:
        m = self.resolve(meeting_id)
        if m is None:
            return "No meeting to attach the note to; start_listening first."
        note = m.add_note(text, kind)
        return f"Saved {note['kind']} to '{m.meta().get('title')}' at {fmt_clock(note['t'])}."

    def get_meeting_notes(self, meeting_id: str | None = None) -> str:
        m = self.resolve(meeting_id)
        if m is None:
            return "No meetings recorded yet."
        notes = m.notes()
        if not notes:
            return f"{self._header(m)}\n(no notes)"
        body = "\n".join(f"[{fmt_clock(n['t'])}] {n['kind'].upper()}: {n['text']}" for n in notes)
        return f"{self._header(m)}\n{body}"

    def rename_meeting(self, title: str, date: str | None = None, meeting_id: str | None = None) -> str:
        m = self.resolve(meeting_id)
        if m is None:
            return "No meetings recorded yet."
        changes: dict = {"title": title.strip()}
        if date:
            try:
                changes["date"] = datetime.fromisoformat(date).date().isoformat()
            except ValueError:
                return "date must be ISO format, e.g. 2026-12-09"
        m.update_meta(**changes)
        return f"Renamed {m.id} to '{changes['title']}'" + (f" ({changes['date']})" if date else "") + "."

    def glossary_location(self) -> str:
        return str(glossary_path())
