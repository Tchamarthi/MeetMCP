"""E4 (RQ3): quality of the two-stage hallucination filter.

From the full AMI test meetings (Mix-Headset):
  * non-speech windows: 2-10 s inside gaps of at least 3 s without annotated
    words, restricted to windows that pass the energy gate and would therefore
    reach Whisper (up to 300);
  * speech windows: 5-10 s with at least 8 annotated words (300).
Each window goes through the chunker; resulting chunks are transcribed with the
deployed decoding settings and *no* filtering. Every segment is labelled a
hallucination (any segment of a non-speech window, or a speech-window segment
with < 20 % of its words in the reference) or real (>= 50 %). Reference words
are used up as they match, so a repetition loop cannot reuse one spoken word. Reports, per
stage and combined, recall (hallucinations removed), precision (share of
removed segments that are hallucinations) and real segments lost.

    python experiments/e4_hallucination.py [--max-windows 300]
"""

from __future__ import annotations

import argparse
import random

import numpy as np

import corpus as C
from collections import Counter

from common import config, pct, ref_tokens_between, save, table, tokens, transcriber
from meetmcp.config import BLOCK_SAMPLES
from meetmcp.pipeline.chunker import Chunker
from meetmcp.pipeline.filters import stage1_drop, stage2_drop

SR = 16000


def consume_fraction(text: str, pool: Counter) -> float:
    """Share of the segment's words found in the window's remaining reference
    words; matched words are used up so repeated segments can't reuse them."""
    toks = tokens(text)
    if not toks:
        return 0.0
    hit = 0
    for t in toks:
        if pool[t] > 0:
            pool[t] -= 1
            hit += 1
    return hit / len(toks)


def chunks_of(audio: np.ndarray, cfg) -> list[np.ndarray]:
    ch = Chunker("Others", cfg)
    out = []
    for i in range(0, len(audio) - BLOCK_SAMPLES + 1, BLOCK_SAMPLES):
        out += ch.feed(i / SR, audio[i:i + BLOCK_SAMPLES])
    out += ch.flush()
    return [c.audio for c in out]


def gaps(words, total: float, min_gap: float = 3.0):
    t, out = 0.0, []
    for w in sorted(words, key=lambda w: w.start):
        if w.start - t >= min_gap:
            out.append((t, w.start))
        t = max(t, w.end)
    if total - t >= min_gap:
        out.append((t, total))
    return out


def main() -> None:
    from meetmcp.replay import load_audio

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-windows", type=int, default=300)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    cfg, asr = config(a.model), transcriber(a.model)
    rng = random.Random(a.seed)

    audio = {m: load_audio(C.ami_audio(m)) for m in C.AMI_TEST}
    words = {m: C.ami_words(m) for m in C.AMI_TEST}

    # Non-speech candidates: one window per qualifying gap, centred, 2-10 s.
    nonspeech_cand = []
    for m in C.AMI_TEST:
        for g0, g1 in gaps(words[m], len(audio[m]) / SR):
            length = min(10.0, g1 - g0 - 0.5)
            if length >= 2.0:
                mid = (g0 + g1) / 2
                nonspeech_cand.append((m, mid - length / 2, mid + length / 2))
    passing = []
    for m, t0, t1 in nonspeech_cand:
        chs = chunks_of(audio[m][int(t0 * SR):int(t1 * SR)], cfg)
        if chs:
            passing.append((m, t0, t1, chs))
    rng.shuffle(passing)
    nonspeech = passing[: a.max_windows]

    # Speech windows: random 5-10 s windows with >= 8 annotated words.
    speech, tries = [], 0
    while len(speech) < a.max_windows and tries < 50 * a.max_windows:
        tries += 1
        m = rng.choice(C.AMI_TEST)
        L = rng.uniform(5, 10)
        t0 = rng.uniform(0, len(audio[m]) / SR - L)
        if sum(1 for w in words[m] if w.start >= t0 and w.end <= t0 + L) >= 8:
            speech.append((m, t0, t0 + L, chunks_of(audio[m][int(t0 * SR):int((t0 + L) * SR)], cfg)))

    segs = []  # (label, stage1_reason, stage2_reason, text)
    for kind, wins in (("nonspeech", nonspeech), ("speech", speech)):
        for i, (m, t0, t1, chs) in enumerate(wins):
            # Each reference word can confirm only one segment: a loop of 29 "Okay."
            # against a single spoken "okay" is 1 real segment and 28 hallucinations.
            pool = Counter(ref_tokens_between(words[m], t0 - 1, t1 + 1)) if kind == "speech" else None
            for c in chs:
                for s in asr.transcribe(c):
                    if kind == "nonspeech":
                        label = "halluc"
                    else:
                        f = consume_fraction(s["text"], pool)
                        label = "halluc" if f < 0.2 else ("real" if f >= 0.5 else None)
                    segs.append((label, stage1_drop(s, cfg), stage2_drop(s["text"]), s["text"], kind,
                                 {k: round(s[k], 3) for k in ("avg_logprob", "no_speech_prob",
                                                               "compression_ratio")} | {
                                     "dur": round(s["end"] - s["start"], 2), "meeting": m,
                                     "window": [round(t0, 2), round(t1, 2)]}))
            if i % 50 == 0:
                print(f"  {kind}: {i}/{len(wins)} windows, {len(segs)} segments", flush=True)

    labelled = [s for s in segs if s[0]]
    H = [s for s in labelled if s[0] == "halluc"]
    R = [s for s in labelled if s[0] == "real"]

    def metrics(removed):
        rem = [s for s in labelled if removed(s)]
        tp = sum(1 for s in rem if s[0] == "halluc")
        return {"recall": tp / max(1, len(H)), "precision": tp / max(1, len(rem)),
                "removed": len(rem), "real_lost": sum(1 for s in rem if s[0] == "real")}

    res = {
        "stage1": metrics(lambda s: bool(s[1])),
        "stage2_only_after_stage1": metrics(lambda s: not s[1] and bool(s[2])),
        "both": metrics(lambda s: bool(s[1]) or bool(s[2])),
    }
    ns_h = [s for s in H if s[4] == "nonspeech"]
    ns_left = [s[3] for s in ns_h if not (s[1] or s[2])]
    summary = {
        "nonspeech_candidates": len(nonspeech_cand), "nonspeech_passing_gate": len(passing),
        "nonspeech_used": len(nonspeech),
        "nonspeech_windows_with_text": sum(1 for *_, chs in nonspeech if chs),
        "speech_windows": len(speech), "segments": len(segs), "hallucinations": len(H),
        "real": len(R), "nonspeech_hallucinations": len(ns_h),
        "nonspeech_removed_share": 1 - len(ns_left) / max(1, len(ns_h)),
        "remaining_nonspeech_examples": sorted(set(ns_left))[:20],
    }
    rows = [[k, pct(v["recall"]), pct(v["precision"]), v["removed"],
             f"{v['real_lost']} / {len(R)} ({pct(v['real_lost'] / max(1, len(R)))})"]
            for k, v in res.items()]
    print(f"\nE4  {len(nonspeech_cand)} non-speech candidates, {len(passing)} pass the energy gate; "
          f"{len(segs)} segments ({len(H)} hallucinated, {len(R)} real)")
    print(table(rows, ["Filter", "Recall", "Precision", "Removed", "Real lost"]))
    print(f"Hallucinations on non-speech windows removed: {pct(summary['nonspeech_removed_share'])}")
    dump = [{"label": s[0], "stage1": s[1], "stage2": s[2], "text": s[3], "window_kind": s[4], **s[5]}
            for s in segs]
    save("e4_hallucination", {"model": a.model, "seed": a.seed, "summary": summary, "results": res,
                              "segments": dump})


if __name__ == "__main__":
    main()
