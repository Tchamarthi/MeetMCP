"""E2 (RQ2) + E8 CPU/memory: end-to-end transcript delay in real-time replay.

Three AMI meetings with individual headsets (ES2004a, IS1009a, TS3003a; first
10 min each) are replayed in real time as two streams through the deployed
asynchronous pipeline (one worker for both streams). The delay of a line is
the time it is written minus the end time of its audio. CPU utilization and
memory of this process are sampled every 5 s (E8).

Takes about 30 minutes of wall-clock time at the default length.

    python experiments/e2_latency.py [--minutes 10] [--meetings ES2004a]
"""

from __future__ import annotations

import argparse
import os
import threading
import time

import numpy as np

import corpus as C
from common import config, save, table, transcriber
from twostream import two_stream


class CpuSampler(threading.Thread):
    def __init__(self, every: float = 5.0):
        super().__init__(daemon=True)
        import psutil

        self.p = psutil.Process()
        self.p.cpu_percent(None)
        self.every, self.cpu, self.rss, self._halt = every, [], [], threading.Event()

    def run(self):
        ncpu = os.cpu_count() or 1
        while not self._halt.wait(self.every):
            self.cpu.append(self.p.cpu_percent(None) / ncpu)  # share of total capacity
            self.rss.append(self.p.memory_info().rss / 2**30)

    def stop(self):
        self._halt.set()
        self.join()


def stats(x: list[float]) -> dict:
    a = np.asarray(x)
    if not len(a):
        return {}
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "max": float(a.max()), "n": int(len(a))}


def main() -> None:
    from meetmcp.replay import replay

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--meetings", nargs="*", default=C.TWO_STREAM)
    ap.add_argument("--model", default="base.en")
    a = ap.parse_args()

    cfg = config(a.model)
    asr = transcriber(a.model)
    inputs = {m: two_stream(m, a.minutes * 60) for m in a.meetings}  # load before timing

    sampler = CpuSampler()
    sampler.start()
    delays = {"Me": [], "Others": []}
    per = {}
    for m, (me, others, _, _) in inputs.items():
        print(f"replaying {m} in real time ({len(me) / 16000 / 60:.1f} min)...", flush=True)
        lines, _ = replay(others, me, cfg, asr, realtime=True)
        d = {"Me": [], "Others": []}
        for l in lines:
            d[l["speaker"]].append(l["written"] - l["end"])
        per[m] = {s: stats(v) for s, v in d.items()}
        per[m]["lines"] = len(lines)
        for s in d:
            delays[s] += d[s]
        print(f"  {m}: Others median {per[m]['Others'].get('median', 0):.1f} s, "
              f"Me median {per[m]['Me'].get('median', 0):.1f} s", flush=True)
    sampler.stop()

    overall = {s: stats(v) for s, v in delays.items()}
    rows = [[s, f"{o['median']:.1f} s", f"{o['p90']:.1f} s", f"{o['max']:.1f} s", o["n"]]
            for s, o in overall.items() if o]
    print("\nE2  Transcript delay (end of speech -> line written)")
    print(table(rows, ["Stream", "Median", "P90", "Max", "Lines"]))
    cpu = {"mean_pct": float(np.mean(sampler.cpu)) if sampler.cpu else None,
           "p95_pct": float(np.percentile(sampler.cpu, 95)) if sampler.cpu else None,
           "rss_gb": {"min": min(sampler.rss), "max": max(sampler.rss)} if sampler.rss else None,
           "logical_cpus": os.cpu_count()}
    print(f"E8  CPU mean {cpu['mean_pct']:.1f} % (p95 {cpu['p95_pct']:.1f} %) of {os.cpu_count()} "
          f"logical CPUs; RSS {cpu['rss_gb']['min']:.2f}-{cpu['rss_gb']['max']:.2f} GB")
    save("e2_latency", {"minutes": a.minutes, "model": a.model, "overall": overall,
                        "meetings": per, "resources": cpu})


if __name__ == "__main__":
    main()
