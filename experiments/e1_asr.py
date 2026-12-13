"""E1 (RQ1): Whisper model choice on a laptop CPU (paper Table IV).

First 10 min of the 16 AMI test meetings (Mix-Headset) and 4 ICSI meetings
(interaction mix), replayed through the deployed pipeline (chunker, decoding
settings, filters) as one Others stream. Reports pooled WER (Whisper English
normalizer, jiwer), real-time factor (processing time / audio, model loading
excluded) and peak memory of the process. Each model runs in its own process
so peak memory is per model. With base.en it also samples memory every 5 s
and records transcript size (E8).

    python experiments/e1_asr.py                      # all three models
    python experiments/e1_asr.py --model base.en --minutes 2 --meetings ES2004a   # quick check
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time

from common import (RESULTS, config, load, pct, pooled_wer, ref_tokens_between, save, table,
                    transcriber)

import corpus as C

MODELS = ["tiny.en", "base.en", "small.en"]


def peak_rss_gb() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**30
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r * 1024 / 2**30


class MemSampler(threading.Thread):
    def __init__(self, every: float = 5.0):
        super().__init__(daemon=True)
        import psutil

        self.p, self.every, self.samples, self._halt = psutil.Process(), every, [], threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.samples.append((time.time(), self.p.memory_info().rss / 2**30))
            self._halt.wait(self.every)

    def stop(self):
        self._halt.set()
        self.join()
        self.samples.append((time.time(), self.p.memory_info().rss / 2**30))


def run_model(model: str, minutes: float, meetings: list[str] | None) -> dict:
    from meetmcp.replay import replay

    cfg = config(model)
    asr = transcriber(model)
    seconds = minutes * 60
    sets = {"AMI": [m for m in C.AMI_TEST if not meetings or m in meetings],
            "ICSI": [m for m in C.ICSI_TEST if not meetings or m in meetings]}
    sampler = MemSampler() if model == "base.en" else None
    if sampler:
        sampler.start()
    out = {"model": model, "minutes": minutes, "corpora": {}}
    total_audio = total_proc = 0.0
    lines_path = RESULTS / f"e1_lines_{model}.jsonl"
    lines_path.unlink(missing_ok=True)
    for corpus, ms in sets.items():
        pairs, per = [], {}
        for m in ms:
            if corpus == "AMI":
                audio, words = load(C.ami_audio(m), seconds), C.ami_words(m)
            else:
                audio, words = load(C.icsi_audio(m), seconds), C.icsi_words(m)
            dur = len(audio) / 16000
            t = time.perf_counter()
            lines, sess = replay(audio, None, cfg, asr)
            proc = time.perf_counter() - t
            total_audio += dur
            total_proc += proc
            lines = sorted((l for l in lines if l["t"] < dur), key=lambda l: l["t"])
            if corpus == "ICSI":
                # exclude lines in untranscribed digit-reading passages
                lines = [l for l in lines if ref_tokens_between(words, l["t"] - 2, l["end"] + 2)]
            ref = " ".join(w.text for w in words if w.start < dur)
            hyp = " ".join(l["text"] for l in lines)
            pairs.append((ref, hyp))
            per[m] = {"wer": pooled_wer([(ref, hyp)])["wer"], "rtf": proc / dur, "lines": len(lines)}
            with lines_path.open("a") as f:
                for l in lines:
                    f.write(json.dumps({**l, "meeting": m}) + "\n")
            print(f"  {model} {m}: WER {pct(per[m]['wer'])}  RTF {per[m]['rtf']:.3f}", flush=True)
        if pairs:
            out["corpora"][corpus] = {"pooled": pooled_wer(pairs), "meetings": per}
    out["rtf"] = total_proc / total_audio
    out["audio_minutes"] = total_audio / 60
    out["peak_ram_gb"] = peak_rss_gb()
    if sampler:
        sampler.stop()
        rss = [s for _, s in sampler.samples]
        out["memory_over_run_gb"] = {"first": rss[0], "min": min(rss), "max": max(rss), "last": rss[-1],
                                     "samples": len(rss)}
        out["transcript_bytes_per_hour"] = lines_path.stat().st_size / (total_audio / 3600)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--meetings", nargs="*")
    ap.add_argument("--json-out")
    a = ap.parse_args()

    if a.model:  # child: one model
        res = run_model(a.model, a.minutes, a.meetings)
        if a.json_out:
            open(a.json_out, "w").write(json.dumps(res))
        else:
            print(json.dumps(res, indent=1))
        return

    results = []
    for model in MODELS:
        tmp = RESULTS / f".e1_{model}.json"
        cmd = [sys.executable, __file__, "--model", model, "--minutes", str(a.minutes),
               "--json-out", str(tmp)] + (["--meetings", *a.meetings] if a.meetings else [])
        subprocess.run(cmd, check=True)
        results.append(json.loads(tmp.read_text()))
        tmp.unlink()

    rows = []
    for r in results:
        c = r["corpora"]
        rows.append([r["model"], pct(c["AMI"]["pooled"]["wer"]) if "AMI" in c else "-",
                     pct(c["ICSI"]["pooled"]["wer"]) if "ICSI" in c else "-",
                     f"{r['rtf']:.2f}", f"{r['peak_ram_gb']:.2f} GB"])
    print("\nTable IV  Speech recognition on this machine")
    print(table(rows, ["Model", "WER AMI", "WER ICSI", "RTF", "Peak RAM"]))
    save("e1_asr", {"minutes": a.minutes, "results": results})


if __name__ == "__main__":
    main()
