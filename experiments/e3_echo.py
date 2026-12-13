"""E3 (RQ3): ablation of echo handling with a simulated speaker leak (Table V).

Same two-stream setup as E2, but each headset is kept only around its own
speaker's annotated words (+-0.3 s), because AMI headsets also pick up nearby
speakers and the Others stream must not contain the user's voice (``--no-mask``
disables this). A simulated loudspeaker-to-microphone path
added to Me (Others delayed 60 ms, low-pass filtered, convolved with an
exponentially decaying room response, RT60 0.3 s, at the level of the user's
own speech). Four configurations: no echo handling, audio gate only, text
removal only, both.

A line is attributed to its true source when at least 50 % of its words occur
in that source's reference words within +-3 s. Reports attribution accuracy
over attributable lines, leaked lines (others' speech labelled Me) and the WER
of the user's speech.

    python experiments/e3_echo.py [--minutes 10]
"""

from __future__ import annotations

import argparse

import corpus as C
from common import (config, match_fraction, pct, pooled_wer, ref_tokens_between, save, table,
                    transcriber)
from twostream import simulated_leak, two_stream

CONFIGS = {
    "None": dict(echo_gate=False, text_echo=False),
    "Audio gate": dict(echo_gate=True, text_echo=False),
    "Text removal": dict(echo_gate=False, text_echo=True),
    "Both (default)": dict(echo_gate=True, text_echo=True),
}


def fractions(line: dict, words, me_spk: str, other_spks: list[str], window: float = 3.0):
    t0, t1 = line["t"] - window, line["end"] + window
    fm = match_fraction(line["text"], ref_tokens_between(words, t0, t1, {me_spk}))
    fo = match_fraction(line["text"], ref_tokens_between(words, t0, t1, set(other_spks)))
    return {"Me": fm, "Others": fo}


def attribute(line: dict, words, me_spk: str, other_spks: list[str]):
    """Paper V-D: a line is attributed to a source when >= 50 % of its words occur
    in that source's reference words within +-3 s. Returns (attributable, correct,
    leaked): correct if attributable to its own label's source; leaked if labelled
    Me but attributable only to Others."""
    f = fractions(line, words, me_spk, other_spks)
    srcs = {s for s, v in f.items() if v >= 0.5}
    if not srcs:
        return False, False, False
    correct = line["speaker"] in srcs
    leaked = line["speaker"] == "Me" and srcs == {"Others"}
    return True, correct, leaked


def main() -> None:
    from meetmcp.replay import replay

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--meetings", nargs="*", default=C.TWO_STREAM)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--no-mask", dest="mask_crosstalk", action="store_false",
                    help="sum raw headsets (keeps crosstalk: the user's voice leaks into Others)")
    ap.add_argument("--mask-crosstalk", dest="mask_crosstalk", action="store_true",
                    help="default: keep each headset only around its own speaker's words")
    ap.set_defaults(mask_crosstalk=True)
    a = ap.parse_args()
    cfg, asr = config(a.model), transcriber(a.model)

    data = {}
    for m in a.meetings:
        me, others, me_spk, other_spks = two_stream(m, a.minutes * 60, a.mask_crosstalk)
        data[m] = (me + simulated_leak(others, me), others, me_spk, other_spks, C.ami_words(m))

    results = {}
    for name, flags in CONFIGS.items():
        n_attr = n_ok = n_me = n_leak = 0
        wrong = {"Me": 0, "Others": 0}
        pairs = []
        for m, (mic, others, me_spk, other_spks, words) in data.items():
            lines, _ = replay(others, mic, cfg, asr, **flags)
            dur = len(mic) / 16000
            me_lines = sorted((l for l in lines if l["speaker"] == "Me"), key=lambda l: l["t"])
            n_me += len(me_lines)
            for l in lines:
                attributable, correct, leaked = attribute(l, words, me_spk, other_spks)
                n_attr += attributable
                n_ok += correct
                n_leak += leaked
                if attributable and not correct:
                    wrong[l["speaker"]] += 1
            ref = " ".join(w.text for w in words if w.speaker == me_spk and w.start < dur)
            pairs.append((ref, " ".join(l["text"] for l in me_lines)))
        results[name] = {"attribution_accuracy": n_ok / max(1, n_attr), "attributable": n_attr,
                         "me_lines": n_me, "leaked": n_leak, "wer_me": pooled_wer(pairs),
                         "misattributed_by_label": wrong}
        r = results[name]
        print(f"  {name}: attrib {pct(r['attribution_accuracy'])}, Me lines {n_me}, "
              f"leaked {n_leak}, WER Me {pct(r['wer_me']['wer'])}, wrong by label {wrong}", flush=True)

    rows = [[k, pct(r["attribution_accuracy"]), r["me_lines"], r["leaked"], pct(r["wer_me"]["wer"])]
            for k, r in results.items()]
    print("\nTable V  Ablation of echo handling (simulated leak)")
    print(table(rows, ["Echo handling", "Attrib. acc.", "Me lines", "Leaked", "WER Me"]))
    none, both = results["None"]["leaked"], results["Both (default)"]["leaked"]
    if none:
        print(f"Leak reduction (both vs none): {pct(1 - both / none)}")
    save("e3_echo" + ("" if a.mask_crosstalk else "_unmasked"), {"mask_crosstalk": a.mask_crosstalk, "minutes": a.minutes, "model": a.model, "meetings": a.meetings, "results": results})


if __name__ == "__main__":
    main()
