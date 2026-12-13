# Experiments (paper Sections V–VI)

All experiments run the **deployed pipeline** (`LiveSession` via `meetmcp.replay`)
on public data: the AMI and ICSI meeting corpora (CC BY 4.0), downloaded into
`data/` by `corpus.py` (about 2 GB). Results go to `results/*.json`, and each
script prints its table.

| Script | RQ | Paper | Data | Time (M-series Mac) |
|---|---|---|---|---|
| `e1_asr.py` | RQ1 model choice | Table IV | 16 AMI + 4 ICSI, first 10 min | ~30 min |
| `e2_latency.py` | RQ2 delay (+E8 CPU) | VI-C | 3 AMI, headsets, real time | ~30 min (real time) |
| `e3_echo.py` | RQ3 echo ablation | Table V | 3 AMI, headsets + simulated leak | ~10 min |
| `e4_hallucination.py` | RQ3 filter | VI-D | 16 AMI full | ~10 min |
| `e5_question.py` | RQ4 end of question | VI-E | 12 AMI scenario (DAs) | <1 min |
| `E6_KIT.md`, `e6_score.py` | RQ5 grounded answers | VI-F | staged calls (manual) | 3 calls |
| `e7_summaries.py` | RQ6 summaries | VI-G | 12 AMI scenario full + LLM agent | ~20 min + agent |
| `e8_resources.py` | RQ7 resources | VI-H | uses E1/E2 results | ~2 min |

```sh
experiments/run_all.sh                 # everything automatic, in order (~1.5 h)
python experiments/e7_summaries.py     # calls `claude -p` (tools off, empty folder)
```

## Definitions and deviations to state in the paper

- **ICSI reference words.** Words with no timing in the NXT release (mainly
  digit-reading passages) are excluded from the reference. Hypothesis lines
  with no timed reference word within ±2 s are excluded too.
- **E3 crosstalk.** AMI headset microphones also pick up the other speakers. Summing
  the other three headsets therefore puts the *user's* voice into Others, which
  can't happen in a real call and which defeats echo handling by design.
  By default, each headset is kept only around its own speaker's annotated
  words (±0.3 s); this is the reported variant (`e3_echo.json`). `--no-mask`
  gives the raw sum (`e3_echo_unmasked.json`) for reference.
- **E3 attribution.** A line counts as correctly attributed if ≥ 50 % of its
  words occur in its labelled source's reference words within ±3 s. A line is
  leaked if it is labelled Me and matches only Others.
- **E5 questions.** These are the elicit-class dialogue acts (el.inf, el.sug,
  el.ass, el.und) of at least 1 s: 405 questions. The original manuscript
  reports 355, a definition that can't be reproduced from its text; update the
  paper with this count.
- **E7 action items.** `*NA*` placeholder sentences in the references mean "no
  actions" and are excluded (18 items; 3 meetings have none).
- **E4 labelling.** Within a speech window, each reference word can confirm
  only one segment. Without this, a hallucinated loop such as 29 × "Okay."
  matched a single spoken "okay" 29 times and was counted as real speech lost
  (15.4 % instead of 1.9 %).
