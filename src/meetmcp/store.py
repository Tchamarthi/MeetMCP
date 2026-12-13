"""Per-meeting storage: metadata, JSONL transcript, notes, activity file, glossary.

Layout under ``data_home()``::

    meetings/<id>/meta.json         title, devices, start/end, stop reason, pid
    meetings/<id>/transcript.jsonl  one segment per line, flushed immediately
    meetings/<id>/notes.jsonl       notes, actions, decisions, questions
    meetings/<id>/activity.json     rewritten every 0.5 s by the recorder
    meetings/<id>/stop              created to request a graceful stop
    meetings/<id>/audio_me.wav      optional, time-aligned
    meetings/<id>/audio_others.wav  optional, time-aligned
    current.json                    id of the meeting being recorded
    glossary.md                     user-editable term -> mishearings map
    vocabulary.txt                  optional short Whisper prompt
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .paths import data_home, meetings_dir

NOTE_KINDS = ("note", "action", "decision", "question")

DEFAULT_GLOSSARY = """\
# MeetMCP glossary
#
# One term per line: the correct spelling, a colon, then the ways the
# recognizer tends to mishear it, separated by commas. The agent applies a
# correction only where the context fits; the transcript itself is never
# changed. Lines starting with '#' are ignored.
#
# Examples:
# Kubernetes: cooper netties, cube nets
# Priya: pre ya, maria
"""


def write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: Path) -> dict | None:
    for _ in range(3):  # tolerate a concurrent atomic replace on Windows
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(0.02)
    return None


def fmt_clock(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def format_line(line: dict) -> str:
    return f"[{fmt_clock(line['t'])}] {line['speaker']}: {line['text']}"


@dataclass
class Meeting:
    id: str
    dir: Path

    # -- paths ---------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def transcript_path(self) -> Path:
        return self.dir / "transcript.jsonl"

    @property
    def notes_path(self) -> Path:
        return self.dir / "notes.jsonl"

    @property
    def activity_path(self) -> Path:
        return self.dir / "activity.json"

    @property
    def stop_path(self) -> Path:
        return self.dir / "stop"

    @property
    def log_path(self) -> Path:
        return self.dir / "recorder.log"

    # -- metadata ------------------------------------------------------
    def meta(self) -> dict:
        return read_json(self.meta_path) or {"id": self.id}

    def update_meta(self, **changes) -> dict:
        meta = self.meta()
        meta.update(changes)
        write_json_atomic(self.meta_path, meta)
        return meta

    # -- transcript ----------------------------------------------------
    def lines(self, since: float | None = None) -> list[dict]:
        out: list[dict] = []
        try:
            with self.transcript_path.open("r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        line = json.loads(raw)
                    except ValueError:
                        continue  # partially written last line after a crash
                    if since is None or line.get("end", line["t"]) >= since:
                        out.append(line)
        except FileNotFoundError:
            pass
        out.sort(key=lambda l: l["t"])
        return out

    # -- notes ---------------------------------------------------------
    def add_note(self, text: str, kind: str = "note") -> dict:
        if kind not in NOTE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(NOTE_KINDS)}")
        note = {"t": time.time(), "kind": kind, "text": text.strip()}
        with self.notes_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(note, ensure_ascii=False) + "\n")
            f.flush()
        return note

    def notes(self) -> list[dict]:
        out = []
        try:
            for raw in self.notes_path.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    try:
                        out.append(json.loads(raw))
                    except ValueError:
                        pass
        except FileNotFoundError:
            pass
        return out

    def activity(self) -> dict | None:
        return read_json(self.activity_path)


class TranscriptWriter:
    """Append-only JSONL writer, flushed per line so it survives crashes."""

    def __init__(self, path: Path):
        self._f = path.open("a", encoding="utf-8")

    def write(self, line: dict) -> None:
        self._f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._f.flush()
        try:
            os.fsync(self._f.fileno())
        except OSError:
            pass

    def close(self) -> None:
        self._f.close()


# ----------------------------------------------------------------------
# Meeting index
# ----------------------------------------------------------------------

def _slug(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return s[:40] or "meeting"


def create_meeting(title: str | None) -> Meeting:
    now = datetime.now()
    base = now.strftime("%Y%m%d-%H%M%S")
    mid = f"{base}-{_slug(title)}" if title else base
    d = meetings_dir() / mid
    d.mkdir(parents=True, exist_ok=False)
    m = Meeting(mid, d)
    m.update_meta(id=mid, title=title or f"Meeting {now:%Y-%m-%d %H:%M}",
                  created=time.time(), status="starting")
    return m


def get_meeting(mid: str) -> Meeting | None:
    d = meetings_dir() / mid
    return Meeting(mid, d) if (d / "meta.json").exists() else None


def all_meetings() -> list[Meeting]:
    ms = [Meeting(p.name, p) for p in meetings_dir().iterdir()
          if p.is_dir() and (p / "meta.json").exists()]
    ms.sort(key=lambda m: m.meta().get("started") or m.meta().get("created") or 0, reverse=True)
    return ms


def current_pointer() -> Path:
    return data_home() / "current.json"


def set_current(mid: str | None) -> None:
    p = current_pointer()
    if mid is None:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    else:
        write_json_atomic(p, {"id": mid})


def get_current() -> Meeting | None:
    data = read_json(current_pointer())
    if not data:
        return None
    return get_meeting(data.get("id", ""))


# ----------------------------------------------------------------------
# Glossary and vocabulary
# ----------------------------------------------------------------------

def glossary_path() -> Path:
    p = data_home() / "glossary.md"
    if not p.exists():
        p.write_text(DEFAULT_GLOSSARY, encoding="utf-8")
    return p


def load_glossary() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for raw in glossary_path().read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        term, _, rest = line.partition(":")
        variants = [v.strip() for v in rest.split(",") if v.strip()]
        if term.strip():
            out[term.strip()] = variants
    return out


def glossary_text() -> str:
    g = load_glossary()
    if not g:
        return f"(glossary is empty; edit {glossary_path()} to add terms)"
    return "\n".join(f"- {t}: {', '.join(v) if v else '(no known mishearings)'}"
                     for t, v in g.items())


def load_vocabulary_prompt() -> str | None:
    p = data_home() / "vocabulary.txt"
    if not p.exists():
        return None
    text = " ".join(p.read_text(encoding="utf-8").split())
    return text[:400] or None
