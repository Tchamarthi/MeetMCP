"""AMI and ICSI corpus access for the experiments (paper V-B).

Both corpora are CC BY 4.0. Audio and annotations are downloaded on demand
into ``data/`` (resumable). Times are seconds from the start of the recording.

    python experiments/corpus.py download            # everything E1-E8 need
    python experiments/corpus.py download --only e1  # subset
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AMI = DATA / "ami"
ICSI = DATA / "icsi"
NITE = "{http://nite.sourceforge.net/}"

AMI_AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.{kind}.wav"
AMI_ANN_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
ICSI_AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/{m}.interaction.wav"
ICSI_ANN_URL = "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_core_NXT.zip"

# Evaluation part of the official AMI full-corpus ASR partition (16 meetings).
AMI_TEST = [f"{b}{x}" for b in ("ES2004", "IS1009", "TS3003", "EN2002") for x in "abcd"]
AMI_SCENARIO_TEST = [m for m in AMI_TEST if not m.startswith("EN")]  # have DAs + summaries
ICSI_TEST = ["Bed004", "Bmr013", "Bro007", "Bns002"]
TWO_STREAM = ["ES2004a", "IS1009a", "TS3003a"]  # E2/E3: individual headsets

# AMI dialogue-act types of the "elicit" class (ontologies/da-types.xml).
ELICIT_TYPES = {"ami_da_5", "ami_da_8", "ami_da_11", "ami_da_13"}
# ICSI word classes that are spoken words (CM = comma/punct, TRUNCW = truncated, ...).
ICSI_WORD_CLASSES = {"W", "APOSS", "ABBR", "LET", "HYPH"}


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str


# ----------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------

def fetch(url: str, dest: Path) -> Path:
    """Resumable download with a simple progress line."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        return dest
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have and r.status == 206 else "wb"
        done = have if mode == "ab" else 0
        with part.open(mode) as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if total:
                    print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.rename(dest)
    return dest


def ensure_annotations() -> None:
    if not (AMI / "annotations" / "words").exists():
        z = fetch(AMI_ANN_URL, AMI / "ami_manual.zip")
        zipfile.ZipFile(z).extractall(AMI / "annotations")
    if not (ICSI / "annotations" / "ICSI" / "Words").exists():
        z = fetch(ICSI_ANN_URL, ICSI / "icsi_nxt.zip")
        zipfile.ZipFile(z).extractall(ICSI / "annotations")


def ami_audio(meeting: str, kind: str = "Mix-Headset") -> Path:
    """kind: 'Mix-Headset' or 'Headset-<channel>'."""
    return fetch(AMI_AUDIO_URL.format(m=meeting, kind=kind), AMI / "audio" / f"{meeting}.{kind}.wav")


def icsi_audio(meeting: str) -> Path:
    return fetch(ICSI_AUDIO_URL.format(m=meeting), ICSI / "audio" / f"{meeting}.interaction.wav")


def download(only: str | None = None) -> None:
    ensure_annotations()
    want = {only} if only else {"e1", "e2"}
    if want & {"e1", "e4", "e5", "e7", "e8"}:
        for m in AMI_TEST:
            ami_audio(m)
    if "e1" in want:
        for m in ICSI_TEST:
            icsi_audio(m)
    if want & {"e2", "e3"}:
        for m in TWO_STREAM:
            for ch in range(4):
                ami_audio(m, f"Headset-{ch}")


# ----------------------------------------------------------------------
# AMI annotations
# ----------------------------------------------------------------------

def _ami_ann() -> Path:
    return AMI / "annotations"


@lru_cache(maxsize=None)
def ami_channels(meeting: str) -> dict[int, str]:
    """Headset channel -> NXT speaker letter."""
    root = ET.parse(_ami_ann() / "corpusResources" / "meetings.xml").getroot()
    for m in root.iter("meeting"):
        if m.get("observation") == meeting:
            return {int(s.get("channel")): s.get("nxt_agent") for s in m.iter("speaker")}
    raise KeyError(meeting)


@lru_cache(maxsize=None)
def _ami_word_index(meeting: str, speaker: str) -> tuple[list[str], dict[str, Word]]:
    path = _ami_ann() / "words" / f"{meeting}.{speaker}.words.xml"
    order, index = [], {}
    for el in ET.parse(path).getroot():
        wid = el.get(f"{NITE}id")
        order.append(wid)
        if el.tag != "w" or el.get("punc") == "true" or el.get("trunc") == "true":
            continue
        try:
            st, en = float(el.get("starttime")), float(el.get("endtime"))
        except (TypeError, ValueError):
            continue
        text = (el.text or "").strip()
        if text:
            index[wid] = Word(st, en, text, speaker)
    return order, index


def ami_words(meeting: str, speakers: list[str] | None = None) -> list[Word]:
    speakers = speakers or sorted(ami_channels(meeting).values())
    out: list[Word] = []
    for s in speakers:
        out += list(_ami_word_index(meeting, s)[1].values())
    return sorted(out, key=lambda w: w.start)


_HREF = re.compile(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


def ami_questions(meeting: str, min_dur: float = 1.0) -> list[tuple[float, float, str]]:
    """Elicit-class dialogue acts of at least ``min_dur`` s: (start, end, text)."""
    out = []
    for spk in sorted(ami_channels(meeting).values()):
        path = _ami_ann() / "dialogueActs" / f"{meeting}.{spk}.dialog-act.xml"
        if not path.exists():
            continue
        order, index = _ami_word_index(meeting, spk)
        pos = {wid: i for i, wid in enumerate(order)}
        for dact in ET.parse(path).getroot():
            ptr = dact.find(f"{NITE}pointer")
            if ptr is None or not any(f"id({t})" in ptr.get("href", "") for t in ELICIT_TYPES):
                continue
            child = dact.find(f"{NITE}child")
            m = _HREF.search(child.get("href", "")) if child is not None else None
            if not m:
                continue
            a, b = m.group(1), m.group(2) or m.group(1)
            ws = [index[w] for w in order[pos[a]:pos[b] + 1] if w in index]
            if not ws:
                continue
            st, en = ws[0].start, ws[-1].end
            if en - st >= min_dur:
                out.append((st, en, " ".join(w.text for w in ws)))
    return sorted(out)


def ami_summary(meeting: str) -> dict[str, list[str]]:
    """Reference abstractive summary: {'abstract': [...], 'actions': [...], 'decisions': [...]}."""
    path = _ami_ann() / "abstractive" / f"{meeting}.abssumm.xml"
    root = ET.parse(path).getroot()
    out: dict[str, list[str]] = {}
    for sec in ("abstract", "actions", "decisions", "problems"):
        el = root.find(sec)
        sents = [s.text.strip() for s in el.iter("sentence") if s.text] if el is not None else []
        out[sec] = [x for x in sents if x.strip("* ").upper() != "NA"]  # "*NA*" = none
    return out


# ----------------------------------------------------------------------
# ICSI annotations
# ----------------------------------------------------------------------

def icsi_words(meeting: str) -> list[Word]:
    """Timed spoken words of all ICSI speakers.

    Words with neither a start nor an end time are dropped: in the NXT release
    these are mostly the digit-reading passages, which carry no timing, so for
    WER they count as untranscribed (paper Table IV note). Words with only one
    of the two times take it for both.
    """
    wdir = ICSI / "annotations" / "ICSI" / "Words"
    out: list[Word] = []
    for path in sorted(wdir.glob(f"{meeting}.*.words.xml")):
        spk = path.name.split(".")[1]
        for e in ET.parse(path).getroot():
            if e.tag != "w" or e.get("c") not in ICSI_WORD_CLASSES:
                continue
            text = (e.text or "").strip()
            try:
                st = float(e.get("starttime")) if e.get("starttime") else None
                en = float(e.get("endtime")) if e.get("endtime") else None
            except ValueError:
                continue
            if not text:
                continue
            if (e.get("c") == "APOSS" or text.startswith("'")) and out and out[-1].speaker == spk:
                prev = out[-1]  # you + 're
                out[-1] = Word(prev.start, en if en is not None else prev.end, prev.text + text, spk)
                continue
            if st is None and en is None:
                continue
            st = en if st is None else st
            en = st if en is None else en
            out.append(Word(st, en, text, spk))
    return sorted(out, key=lambda w: w.start)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download"])
    ap.add_argument("--only", choices=["e1", "e2", "e3", "e4", "e5", "e7", "e8"])
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.only)


if __name__ == "__main__":
    sys.exit(main())
