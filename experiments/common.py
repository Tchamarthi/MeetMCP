"""Shared helpers: normalization, WER, source matching, results, environment."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from meetmcp.config import Config  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

_norm = None


def normalize(text: str) -> str:
    """Whisper's English text normalizer (paper V-D, E1)."""
    global _norm
    if _norm is None:
        from whisper.normalizers import EnglishTextNormalizer

        _norm = EnglishTextNormalizer()
    return _norm(text)


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def pooled_wer(pairs: list[tuple[str, str]]) -> dict:
    """WER pooled over (reference, hypothesis) pairs after normalization."""
    import jiwer

    refs, hyps = [], []
    for r, h in pairs:
        r, h = normalize(r), normalize(h)
        if not r.strip():
            continue
        refs.append(r)
        hyps.append(h if h.strip() else "")
    out = jiwer.process_words(refs, hyps)
    n = out.hits + out.substitutions + out.deletions
    return {"wer": out.wer, "substitutions": out.substitutions, "deletions": out.deletions,
            "insertions": out.insertions, "ref_words": n}


def match_fraction(text: str, ref_tokens: list[str]) -> float:
    """Share of the line's (normalized) words that occur in the reference tokens."""
    toks = tokens(text)
    if not toks:
        return 0.0
    pool = Counter(ref_tokens)
    hit = 0
    for t in toks:
        if pool[t] > 0:
            pool[t] -= 1
            hit += 1
    return hit / len(toks)


def ref_tokens_between(words, t0: float, t1: float, speakers=None) -> list[str]:
    out = []
    for w in words:
        if w.end >= t0 and w.start <= t1 and (speakers is None or w.speaker in speakers):
            out += tokens(w.text)
    return out


_asr_cache: dict = {}


def transcriber(model: str):
    from meetmcp.pipeline.asr import WhisperTranscriber

    if model not in _asr_cache:
        cfg = Config()
        cfg.whisper_model = model
        _asr_cache[model] = WhisperTranscriber(cfg)
    return _asr_cache[model]


def config(model: str = "base.en") -> Config:
    cfg = Config()
    cfg.whisper_model = model
    cfg.use_vocabulary_prompt = False  # disabled in all experiments (paper IV-D)
    return cfg


def load(path, seconds: float | None = None, offset: float = 0.0) -> np.ndarray:
    from meetmcp.replay import load_audio

    return load_audio(path, offset, seconds)


def save(name: str, data: dict) -> Path:
    data = {"experiment": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": environment(), **data}
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(data, indent=1, default=float))
    print(f"\nsaved {p}")
    return p


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def environment() -> dict:
    """Hardware/software record for the paper's Section V-C."""
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                         capture_output=True, text=True).stdout.strip()
            info["ram_gb"] = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                                capture_output=True, text=True).stdout) / 2**30
            info["model"] = subprocess.run(["sysctl", "-n", "hw.model"],
                                           capture_output=True, text=True).stdout.strip()
        elif sys.platform == "win32":
            info["cpu"] = platform.processor()
    except Exception:
        pass
    for mod in ("whisper", "torch", "numpy", "mcp", "jiwer"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    try:
        from importlib.metadata import version

        info["openai-whisper"] = version("openai-whisper")
        info["mcp"] = version("mcp")
        info["jiwer"] = version("jiwer")
    except Exception:
        pass
    return info


def table(rows: list[list], header: list[str]) -> str:
    cols = [header] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cols) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w[i]) for i, c in enumerate(r))  # noqa: E731
    return "\n".join([line(header), "  ".join("-" * x for x in w)] + [line(r) for r in cols[1:]])
