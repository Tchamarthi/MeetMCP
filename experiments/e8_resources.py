"""E8 (RQ7): resource use and the forgotten-recording safeguard.

Measured here:
  * memory of an idle MCP server process, as started by an agent;
  * the auto-stop condition on a simulated clock: 2 min of meeting audio
    followed by silence; reports when it fires relative to the last speech.
Collected from other runs (if present):
  * CPU and memory during the real-time replay of E2 (results/e2_latency.json);
  * memory over the E1 run and transcript disk use per hour (results/e1_asr.json);
  * disk use of saved audio (computed: two 16 kHz 16-bit mono streams).

    python experiments/e8_resources.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

import corpus as C
from common import RESULTS, ROOT, config, save, transcriber


def idle_server_memory(wait_s: float = 5.0) -> dict:
    import psutil

    exe = shutil.which("meetmcp-server") or str(ROOT / ".venv" / "bin" / "meetmcp-server")
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        time.sleep(wait_s)
        mi = psutil.Process(p.pid).memory_info()
        out = {"rss_mb": mi.rss / 2**20, "vms_mb": mi.vms / 2**20}
        if sys.platform == "win32":
            out["private_mb"] = getattr(mi, "private", 0) / 2**20
        return out
    finally:
        p.terminate()
        p.wait(timeout=5)


def auto_stop_simulation(speech_s: float = 120.0, silence_s: float = 20 * 60) -> dict:
    """Replay 2 min of meeting audio, then advance a simulated clock through
    silence and evaluate the recorder's auto-stop rule every 0.25 s."""
    from meetmcp.recorder import should_auto_stop
    from meetmcp.replay import load_audio, replay

    cfg = config()
    audio = load_audio(C.ami_audio("ES2004a"), 0, speech_s)
    lines, session = replay(audio, None, cfg, transcriber(cfg.whisper_model))
    t0 = 0.0
    last = session.last_line_t
    t = speech_s
    while t < speech_s + silence_s:
        if should_auto_stop(t, last, t0, cfg):
            return {"fired_at_s": t, "last_speech_s": last, "after_last_speech_min": (t - last) / 60,
                    "lines": len(lines)}
        t += cfg.stop_poll_s
    return {"fired_at_s": None, "last_speech_s": last}


def main() -> None:
    res: dict = {}
    res["idle_mcp_server"] = idle_server_memory()
    print(f"Idle MCP server: RSS {res['idle_mcp_server']['rss_mb']:.0f} MB")
    res["auto_stop"] = auto_stop_simulation()
    a = res["auto_stop"]
    print(f"Auto-stop fired {a['after_last_speech_min']:.2f} min after the last transcribed speech"
          if a.get("fired_at_s") else "Auto-stop did NOT fire")
    res["saved_audio_mb_per_hour"] = 2 * 16000 * 2 * 3600 / 1e6
    print(f"Saved audio: {res['saved_audio_mb_per_hour']:.0f} MB per hour (computed)")

    e2 = RESULTS / "e2_latency.json"
    if e2.exists():
        r = json.loads(e2.read_text())["resources"]
        res["during_e2"] = r
        print(f"During E2: CPU mean {r['mean_pct']:.1f} % (p95 {r['p95_pct']:.1f} %), "
              f"RSS {r['rss_gb']['min']:.2f}-{r['rss_gb']['max']:.2f} GB")
    e1 = RESULTS / "e1_asr.json"
    if e1.exists():
        for r in json.loads(e1.read_text())["results"]:
            if r["model"] == "base.en" and "memory_over_run_gb" in r:
                res["memory_over_e1_base_en"] = r["memory_over_run_gb"]
                res["transcript_kb_per_hour"] = r["transcript_bytes_per_hour"] / 1024
                mem = r["memory_over_run_gb"]
                print(f"Over E1 (base.en, {r['audio_minutes']:.0f} min): RSS {mem['min']:.2f}-{mem['max']:.2f} GB "
                      f"(first {mem['first']:.2f}, last {mem['last']:.2f}); transcript "
                      f"{res['transcript_kb_per_hour']:.0f} KB per hour")
    save("e8_resources", res)


if __name__ == "__main__":
    main()
