"""E7 (RQ6): post-meeting summaries and action items vs. AMI references.

The 12 AMI scenario test meetings are transcribed in full by MeetMCP
(base.en, Mix-Headset as one Others stream). For each transcript, a separate
agent instance that sees *only* that transcript (no tools, no MCP servers,
empty working folder, never the references) writes a summary, decisions and
action items in the format of the wrap-up skill.

Scores: ROUGE-1/2/L F1 of the summary against the reference abstract, and
the recall of reference action items (found if some agent action item reaches a
ROUGE-1 recall >= 0.5 against it).

    python experiments/e7_summaries.py [--agent-cmd "claude -p --model sonnet"]

Transcripts and agent outputs are cached in results/e7/; delete them to redo.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import tempfile
from datetime import datetime, timezone

import corpus as C
from common import RESULTS, config, save, table, transcriber

OUT = RESULTS / "e7"

PROMPT = """You are given the transcript of a meeting, produced by an on-device speech \
recognizer (about 30 % word error rate; all participants share the label "Others"). \
Using only this transcript, write the meeting wrap-up in exactly this format:

## Summary
<3-6 sentences>

## Decisions
- <one decision per line, or "- none">

## Action items
- [owner or "unassigned"] <action>

Write nothing else. Do not use any tools.

Transcript:
{transcript}
"""

DEFAULT_AGENT = ("claude -p --tools '' --strict-mcp-config --no-session-persistence "
                 "--model sonnet")


def transcript_text(lines: list[dict]) -> str:
    def clock(t: float) -> str:
        return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S")
    return "\n".join(f"[{clock(l['t'])}] {l['speaker']}: {l['text']}"
                     for l in sorted(lines, key=lambda l: l["t"]))


def section(text: str, name: str) -> str:
    m = re.search(rf"^##\s*{name}\s*$(.*?)(?=^##\s|\Z)", text, re.S | re.M | re.I)
    return m.group(1).strip() if m else ""


def bullets(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("-", "*")):
            # Keep the owner ("[Industrial designer] Work on ..."): the references
            # name owners by role ("The industrial designer will ..."). Drop only
            # the placeholder "unassigned".
            m = re.match(r"^[-*]\s*(?:\[([^\]]*)\]\s*)?(.*)$", line)
            owner, rest = (m.group(1) or "").strip(), m.group(2).strip()
            if owner.lower() in ("unassigned", "owner", "me", ""):
                owner = ""
            item = f"{owner} {rest}".strip() if rest else ""
            if item and item.lower() != "none":
                out.append(item)
    return out


def main() -> None:
    from meetmcp.replay import load_audio, replay
    from rouge_score import rouge_scorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-cmd", default=DEFAULT_AGENT)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--meetings", nargs="*", default=C.AMI_SCENARIO_TEST)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = config(a.model)

    for m in a.meetings:
        tpath = OUT / f"{m}.transcript.txt"
        if not tpath.exists():
            print(f"transcribing {m} ...", flush=True)
            lines, _ = replay(load_audio(C.ami_audio(m)), None, cfg, transcriber(a.model))
            tpath.write_text(transcript_text(lines))
        apath = OUT / f"{m}.agent.md"
        if not apath.exists():
            print(f"agent wrap-up for {m} ...", flush=True)
            with tempfile.TemporaryDirectory() as empty:  # the agent sees nothing else
                r = subprocess.run(shlex.split(a.agent_cmd), input=PROMPT.format(transcript=tpath.read_text()),
                                   capture_output=True, text=True, cwd=empty, timeout=900)
            if r.returncode != 0 or "## Summary" not in r.stdout:
                raise SystemExit(f"agent failed for {m}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            apath.write_text(r.stdout)

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    per, r1, r2, rl = {}, [], [], []
    ref_actions = found = 0
    missed = []
    for m in a.meetings:
        out = (OUT / f"{m}.agent.md").read_text()
        ref = C.ami_summary(m)
        s = sc.score(" ".join(ref["abstract"]), section(out, "Summary"))
        r1.append(s["rouge1"].fmeasure)
        r2.append(s["rouge2"].fmeasure)
        rl.append(s["rougeL"].fmeasure)
        agent_actions = bullets(section(out, "Action items"))
        hits = []
        for ra in ref["actions"]:
            best = max((sc.score(ra, aa)["rouge1"].recall for aa in agent_actions), default=0.0)
            hits.append(best >= 0.5)
            if best < 0.5:
                missed.append((m, ra))
        ref_actions += len(ref["actions"])
        found += sum(hits)
        per[m] = {"rouge1": r1[-1], "rouge2": r2[-1], "rougeL": rl[-1],
                  "ref_actions": len(ref["actions"]), "found": sum(hits), "agent_actions": len(agent_actions)}

    mean = lambda x: sum(x) / len(x)  # noqa: E731
    print("\nE7  Post-meeting summaries (12 AMI scenario test meetings)")
    print(table([[f"{mean(r1):.3f}", f"{mean(r2):.3f}", f"{mean(rl):.3f}",
                  f"{found}/{ref_actions} ({100 * found / max(1, ref_actions):.1f} %)"]],
                ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1", "Action items found"]))
    if missed:
        print("Missed reference action items:")
        for m, ra in missed:
            print(f"  {m}: {ra}")
    save("e7_summaries", {"agent_cmd": a.agent_cmd, "asr_model": a.model,
                          "rouge1": mean(r1), "rouge2": mean(r2), "rougeL": mean(rl),
                          "action_recall": found / max(1, ref_actions), "ref_actions": ref_actions,
                          "found": found, "missed": missed, "meetings": per})


if __name__ == "__main__":
    main()
