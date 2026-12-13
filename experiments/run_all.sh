#!/bin/sh
# Runs the automatic experiments in order. E2 measures latency in real time, so
# leave the machine otherwise idle while it runs. E6 is manual (E6_KIT.md);
# E7 calls an LLM agent and is run separately: python experiments/e7_summaries.py
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results
log() { echo "=== $(date '+%H:%M:%S') $*"; }
log download;            $PY experiments/corpus.py download
log E5 questions;        $PY experiments/e5_question.py
log E1 models;           $PY experiments/e1_asr.py
log E3 echo masked;      $PY experiments/e3_echo.py
log E3 echo unmasked;    $PY experiments/e3_echo.py --no-mask
log E4 hallucination;    $PY experiments/e4_hallucination.py
log E2 latency;          $PY experiments/e2_latency.py
log E8 resources;        $PY experiments/e8_resources.py
log done
