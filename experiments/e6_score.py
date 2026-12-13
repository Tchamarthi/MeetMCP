"""E6 (RQ5) scoring: distribution per category, Cohen's kappa, time to answer.

    python experiments/e6_score.py e6_questions.csv e6_answers.csv rater1.csv rater2.csv

* e6_questions.csv: id, category, question, answer_key, notes (from the asker)
* e6_answers.csv:   answer_no, call, time, seconds_to_answer, used_wait,
                    question_id (filled by the asker), agent_answer
* rater*.csv:       answer_no, correct (0/1/2), grounded (0/1), notes

Answers without a question_id (e.g. /ans pressed when no question had been
asked) are reported but excluded from the scores. If a question was answered
more than once, the last answer counts (the user's final attempt).
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def cohen_kappa(a: list, b: list) -> float:
    """Cohen's kappa for two raters over the same items (nominal labels)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def read(path: str, key: str) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r[key].strip(): r for r in csv.DictReader(f) if r.get(key, "").strip()}


def main(argv: list[str]) -> None:
    if len(argv) != 4:
        sys.exit(__doc__)
    qs = read(argv[0], "id")
    answers = read(argv[1], "answer_no")
    r1, r2 = read(argv[2], "answer_no"), read(argv[3], "answer_no")

    unmapped = [a for a, r in answers.items() if not r.get("question_id", "").strip()]
    by_q: dict[str, str] = {}
    for a in sorted(answers):
        qid = answers[a].get("question_id", "").strip()
        if qid:
            if qid not in qs:
                print(f"warning: {a} maps to unknown question id {qid!r}")
                continue
            by_q[qid] = a  # last answer wins
    rated = [(q, a) for q, a in sorted(by_q.items())
             if r1.get(a, {}).get("correct", "").strip() != "" and r2.get(a, {}).get("correct", "").strip() != ""]
    not_asked = sorted(set(qs) - set(by_q))
    print(f"{len(answers)} answers; {len(unmapped)} without a question id; {len(by_q)} questions answered "
          f"of {len(qs)}; {len(rated)} rated by both raters")
    if not_asked:
        print(f"questions with no answer: {', '.join(not_asked)}")

    c1 = [int(r1[a]["correct"]) for _, a in rated]
    c2 = [int(r2[a]["correct"]) for _, a in rated]
    g1 = [int(r1[a]["grounded"]) for _, a in rated]
    g2 = [int(r2[a]["grounded"]) for _, a in rated]
    k_c, k_g = cohen_kappa(c1, c2), cohen_kappa(g1, g2)
    print(f"Cohen's kappa  correctness: {k_c:.2f}   groundedness: {k_g:.2f}")

    by_cat = defaultdict(list)
    for (q, a), x, y, gx, gy in zip(rated, c1, c2, g1, g2):
        by_cat[qs[q]["category"]].append(((x + y) / 2, (gx + gy) / 2, a))
    print("\nCategory     n   correct(2)  partly(1)  wrong(0)  grounded")
    table = {}
    for cat, v in sorted(by_cat.items()):
        sc = [round(x + 1e-9) for x, _, _ in v]  # consensus = mean of raters, .5 rounds up
        table[cat] = {"n": len(v), "correct": sc.count(2), "partly": sc.count(1), "wrong": sc.count(0),
                      "grounded": sum(g for _, g, _ in v) / len(v)}
        t = table[cat]
        print(f"{cat:<11}{t['n']:>3}   {t['correct']:>9}  {t['partly']:>9}  {t['wrong']:>8}  {100 * t['grounded']:6.1f} %")
    allc = [round((x + y) / 2 + 1e-9) for x, y in zip(c1, c2)]
    n = max(1, len(rated))
    grounded = sum((x + y) / 2 for x, y in zip(g1, g2)) / n
    print(f"{'all':<11}{len(rated):>3}   {allc.count(2):>9}  {allc.count(1):>9}  {allc.count(0):>8}  {100 * grounded:6.1f} %")
    print(f"\nRated correct (2) by consensus: {100 * allc.count(2) / n:.1f} %; "
          f"at least partly correct: {100 * (allc.count(2) + allc.count(1)) / n:.1f} %")

    times = [float(answers[a]["seconds_to_answer"]) for _, a in rated if answers[a].get("seconds_to_answer")]
    if times:
        print(f"Time to answer: median {statistics.median(times):.1f} s, range {min(times):.1f}-{max(times):.1f} s")

    dis = [(q, a) for (q, a), x, y, gx, gy in zip(rated, c1, c2, g1, g2) if x != y or gx != gy]
    if dis:
        print("\nDisagreements (resolve for the error analysis):")
        for q, a in dis:
            print(f"  {q} ({a}): correct {r1[a]['correct']}/{r2[a]['correct']}, grounded "
                  f"{r1[a]['grounded']}/{r2[a]['grounded']} | {r1[a].get('notes', '')} | {r2[a].get('notes', '')}")

    out = Path(__file__).resolve().parent.parent / "results" / "e6_answers_scored.json"
    out.write_text(json.dumps({
        "answers": len(answers), "unmapped": len(unmapped), "questions_answered": len(by_q),
        "questions": len(qs), "rated": len(rated), "kappa_correct": k_c, "kappa_grounded": k_g,
        "by_category": table, "correct_rate": allc.count(2) / n,
        "partly_or_better_rate": (allc.count(2) + allc.count(1)) / n, "grounded_rate": grounded,
        "median_seconds": statistics.median(times) if times else None,
        "disagreements": [q for q, _ in dis]}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
