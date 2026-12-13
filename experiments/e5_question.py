"""E5 (RQ4): end-of-question detection timing.

Questions are the AMI elicit-class dialogue acts of at least 1 s in the 12
scenario test meetings (the EN2002 meetings have no dialogue-act annotations).
The user is assumed to request help halfway through the question; the quiet
condition of ``wait_for_question`` (no voice activity on the mixed Others
stream for Q seconds) is applied for Q = 1.5, 2.5 and 3.5 s. Voice activity
uses the same 100 ms blocks and energy threshold as the recorder.

Reports the rate of early returns (before the question ends), the waiting
time after its end, and the rate of time-outs (no quiet gap within 45 s).

    python experiments/e5_question.py
"""

from __future__ import annotations

import argparse

import numpy as np

import corpus as C
from common import config, pct, save, table
from meetmcp.config import BLOCK_SAMPLES

SR = 16000
BLOCK_S = BLOCK_SAMPLES / SR


def voiced_blocks(audio: np.ndarray, thr: float) -> np.ndarray:
    n = len(audio) // BLOCK_SAMPLES
    b = audio[: n * BLOCK_SAMPLES].reshape(n, BLOCK_SAMPLES).astype(np.float64)
    return np.sqrt((b ** 2).mean(axis=1)) >= thr


def first_done(voiced: np.ndarray, request: float, quiet: float, timeout: float) -> float | None:
    """Earliest time >= request at which the stream has been quiet for `quiet` s."""
    i0 = int(request / BLOCK_S)
    last_voice_end = None
    for i in range(max(0, i0 - int(quiet / BLOCK_S) - 1), i0):
        if voiced[i]:
            last_voice_end = (i + 1) * BLOCK_S
    t = request
    i = i0
    while t <= request + timeout and i < len(voiced):
        ref = last_voice_end if last_voice_end is not None else -1e9
        if t - ref >= quiet:
            return t
        if voiced[i]:
            last_voice_end = (i + 1) * BLOCK_S
        i += 1
        t = i * BLOCK_S
    return None


def main() -> None:
    from meetmcp.replay import load_audio

    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", type=float, nargs="*", default=[1.5, 2.5, 3.5])
    ap.add_argument("--timeout", type=float, default=45.0)
    a = ap.parse_args()
    cfg = config()

    questions = []
    for m in C.AMI_SCENARIO_TEST:
        v = voiced_blocks(load_audio(C.ami_audio(m)), cfg.energy_threshold)
        questions += [(m, st, en, v) for st, en, _ in C.ami_questions(m, min_dur=1.0)]
    print(f"{len(questions)} questions of at least 1 s in {len(C.AMI_SCENARIO_TEST)} meetings")

    results = {}
    for q in a.quiet:
        early = timeouts = 0
        waits = []
        for m, st, en, v in questions:
            req = (st + en) / 2
            done = first_done(v, req, q, a.timeout)
            if done is None:
                timeouts += 1
            elif done < en:
                early += 1
            else:
                waits.append(done - en)
        n = len(questions)
        results[str(q)] = {"early_rate": early / n, "timeout_rate": timeouts / n,
                           "median_wait_s": float(np.median(waits)) if waits else None,
                           "n": n, "early": early, "timeouts": timeouts}
    rows = [[f"{q} s", pct(r["early_rate"]), f"{r['median_wait_s']:.1f} s", pct(r["timeout_rate"])]
            for q, r in results.items()]
    print("\nE5  End-of-question detection (request halfway through the question)")
    print(table(rows, ["Quiet threshold", "Early return", "Median wait after end", "Time-out (45 s)"]))
    save("e5_question", {"questions": len(questions), "timeout_s": a.timeout, "results": results})


if __name__ == "__main__":
    main()
