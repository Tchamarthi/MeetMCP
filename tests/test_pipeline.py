"""Unit tests for the OS-independent pipeline (no Whisper, no audio devices)."""

from __future__ import annotations

import numpy as np
import pytest

from meetmcp.capture.base import BlockFramer, LoopbackMixer
from meetmcp.config import BLOCK_SAMPLES, SAMPLE_RATE, Config
from meetmcp.pipeline.chunker import Chunk, Chunker
from meetmcp.pipeline.echo_gate import EchoGate, ReferenceBuffer
from meetmcp.pipeline.filters import remove_text_echo, stage1_drop, stage2_drop
from meetmcp.pipeline.session import ME, OTHERS, LiveSession
from meetmcp.replay import replay

CFG = Config()
rng = np.random.default_rng(0)


def tone(seconds: float, amp: float = 0.1, f: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def speechlike(seconds: float, seed: int, amp: float = 0.2) -> np.ndarray:
    """Noise with a syllable-rate (~4 Hz) random envelope."""
    r = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE)
    frames = int(seconds / 0.06) + 2
    env = np.repeat(r.uniform(0.0, 1.0, frames) ** 2, int(0.06 * SAMPLE_RATE))[:n]
    return (amp * env * r.standard_normal(n)).astype(np.float32)


def blocks(x: np.ndarray):
    for i in range(0, len(x), BLOCK_SAMPLES):
        b = x[i:i + BLOCK_SAMPLES]
        if len(b) == BLOCK_SAMPLES:
            yield i / SAMPLE_RATE, b


# ----------------------------------------------------------------------
# Chunker
# ----------------------------------------------------------------------

def run_chunker(x: np.ndarray, t0: float = 0.0) -> list[Chunk]:
    ch = Chunker(OTHERS, CFG)
    out = []
    for t, b in blocks(x):
        out += ch.feed(t0 + t, b)
    return out + ch.flush()


def test_chunk_ends_on_silence_after_min_length():
    x = np.concatenate([tone(3.0), np.zeros(SAMPLE_RATE, np.float32), tone(1.0)])
    chunks = run_chunker(x)
    assert chunks[0].reason == "silence"
    assert 3.6 <= len(chunks[0].audio) / SAMPLE_RATE <= 4.1


def test_chunk_capped_at_max_length():
    chunks = run_chunker(tone(25.0))
    assert [round(len(c.audio) / SAMPLE_RATE) for c in chunks] == [10, 10, 5]
    assert chunks[0].reason == "max"


def test_short_pause_does_not_end_chunk_before_min():
    x = np.concatenate([tone(0.5), np.zeros(int(0.8 * SAMPLE_RATE), np.float32), tone(2.0),
                        np.zeros(SAMPLE_RATE, np.float32)])
    chunks = run_chunker(x)
    assert len(chunks) == 1


def test_preroll_kept():
    x = np.concatenate([np.zeros(SAMPLE_RATE, np.float32), tone(2.5), np.zeros(SAMPLE_RATE, np.float32)])
    c = run_chunker(x)[0]
    assert c.start == pytest.approx(0.7)  # three blocks of pre-roll


def test_too_little_voice_is_discarded():
    x = np.concatenate([tone(0.2), np.zeros(2 * SAMPLE_RATE, np.float32)])
    assert run_chunker(x) == []


def test_loopback_gap_closes_chunk():
    ch = Chunker(OTHERS, CFG)
    out = []
    for t, b in blocks(tone(1.0)):
        out += ch.feed(t, b)
    assert out == []
    assert ch.tick(1.0 + 0.2) == []
    closed = ch.tick(1.0 + 0.35)
    assert len(closed) == 1 and closed[0].reason == "gap"


def test_delivery_latency_is_not_a_pause():
    """Regression: blocks arrive ~0.3 s after their audio (mixer latency + pipe).

    Live capture on macOS showed every chunk closing after 0.3-0.5 s with
    reason "gap" because the pause was measured from block timestamps."""
    ch = Chunker(OTHERS, CFG)
    out = []
    for t, b in blocks(tone(6.0)):
        arrival = t + 0.1 + 0.3
        out += ch.feed(t, b, arrival=arrival)
        for k in range(1, 4):  # ticks between deliveries
            out += ch.tick(arrival + k * 0.03)
    assert out == []
    closed = ch.tick(arrival + 0.35)
    assert len(closed) == 1 and round(len(closed[0].audio) / SAMPLE_RATE) == 6


# ----------------------------------------------------------------------
# Echo gate
# ----------------------------------------------------------------------

def leak(x: np.ndarray, delay_s: float = 0.06, gain: float = 0.6) -> np.ndarray:
    d = int(delay_s * SAMPLE_RATE)
    y = np.concatenate([np.zeros(d, np.float32), x])[: len(x)]
    # simple room: decaying echo taps
    out = y.copy()
    for k, g in ((160, 0.5), (480, 0.3), (1200, 0.15)):
        out[k:] += g * y[:-k]
    return (gain * out).astype(np.float32)


def gate_for(others: np.ndarray, mic: np.ndarray, start: float = 100.0):
    ref = ReferenceBuffer(90.0)
    for t, b in blocks(others):
        ref.write(start + t, b)
    gate = EchoGate(CFG, ref)
    return gate.process(Chunk(ME, start, mic, voiced_s=len(mic) / SAMPLE_RATE, reason="test"))


def test_echo_only_chunk_is_dropped():
    others = speechlike(6.0, seed=1)
    res = gate_for(others, leak(others))
    assert res.chunk is None


def test_own_voice_with_silent_speakers_is_kept_unchanged():
    me = speechlike(4.0, seed=2)
    res = gate_for(np.zeros_like(me), me)
    assert res.chunk is not None
    np.testing.assert_array_equal(res.chunk.audio, me)


def test_user_talking_over_speakers_is_kept():
    others = speechlike(6.0, seed=3)
    me = speechlike(6.0, seed=4, amp=0.3)
    res = gate_for(others, leak(others) + me)
    assert res.chunk is not None
    assert res.own_s > 2.0


def test_reference_buffer_reads_zeros_for_gaps():
    ref = ReferenceBuffer(90.0)
    ref.write(10.0, np.ones(BLOCK_SAMPLES, np.float32))
    x = ref.read(9.95, 3 * BLOCK_SAMPLES)
    assert x[:800].sum() == 0 and x[800:2400].sum() == 1600 and x[2400:].sum() == 0


# ----------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------

def test_stage1():
    assert stage1_drop({"compression_ratio": 2.6}, CFG) == "compression_ratio"
    assert stage1_drop({"avg_logprob": -1.2, "no_speech_prob": 0.7}, CFG)
    assert stage1_drop({"avg_logprob": -1.2, "no_speech_prob": 0.3}, CFG) is None
    assert stage1_drop({"avg_logprob": -0.3, "no_speech_prob": 0.9}, CFG) is None


@pytest.mark.parametrize("text,reason", [
    ("I am here. I am here. I am here.", "repeated_sentence"),
    ("we need to go to the store now and then we need to go to the store now", "repeated_6gram"),
    ("yes no maybe no yes maybe maybe yes no no maybe yes", "low_diversity"),
    ("Thanks for watching!", "stock_phrase"),
    ("Subtitles by the Amara.org community", "stock_phrase"),
])
def test_stage2_drops(text, reason):
    assert stage2_drop(text) == reason


@pytest.mark.parametrize("text", [
    "How long would it take to add retry logic to the payment client?",
    "Thank you.",
    "Okay, so the next item on the agenda is the remote control design.",
])
def test_stage2_keeps_real_speech(text):
    assert stage2_drop(text) is None


def test_text_echo_removes_repeated_run():
    me = "I think the retry logic would go in the payment client okay"
    others = ["the retry logic would go in the payment client"]
    assert remove_text_echo(me, others, CFG) == "I think okay"


def test_text_echo_discards_line_if_little_remains():
    assert remove_text_echo("the payment client, yeah", ["about the payment client"], CFG) is None


def test_text_echo_keeps_short_overlap():
    me = "yes I agree with that plan"
    assert remove_text_echo(me, ["do you agree"], CFG) == me


# ----------------------------------------------------------------------
# Capture plumbing
# ----------------------------------------------------------------------

def test_block_framer_timestamps_contiguous():
    got = []
    f = BlockFramer(lambda t, b: got.append((t, len(b))))
    f.push(np.zeros(800, np.float32), arrival=10.05)
    f.push(np.zeros(2400, np.float32), arrival=10.2)
    assert [round(t, 3) for t, _ in got] == [10.0, 10.1]
    assert all(n == BLOCK_SAMPLES for _, n in got)


def test_mixer_sums_devices_and_keeps_gaps():
    got = []
    m = LoopbackMixer(lambda t, b: got.append((round(t, 2), b.copy())), latency=0.25)
    a = np.full(BLOCK_SAMPLES, 0.1, np.float32)
    m.push("A", a, arrival=100.1)          # slot 100.0
    m.push("B", a, arrival=100.1)          # same slot, other device
    m.push("A", a, arrival=100.6)          # slot 100.5 (gap in between)
    m._drain(101.0)
    assert [t for t, _ in got] == [100.0, 100.5]
    assert got[0][1][0] == pytest.approx(0.2)


# ----------------------------------------------------------------------
# Session (with a fake recognizer)
# ----------------------------------------------------------------------

class FakeASR:
    """Returns one segment per chunk; text keyed by chunk loudness."""

    def __init__(self, text_for=None):
        self.calls = []
        self.text_for = text_for or (lambda audio: "hello there general kenobi")

    def transcribe(self, audio, prompt=None):
        self.calls.append(len(audio))
        return [{"start": 0.0, "end": len(audio) / SAMPLE_RATE, "text": self.text_for(audio),
                 "avg_logprob": -0.2, "no_speech_prob": 0.01, "compression_ratio": 1.2}]


def test_session_labels_streams():
    others = np.concatenate([speechlike(3.0, 5), np.zeros(4 * SAMPLE_RATE, np.float32)])
    me = np.concatenate([np.zeros(4 * SAMPLE_RATE, np.float32), speechlike(3.0, 6)])
    texts = iter(["what is the status of the ticket", "it is almost done"])
    lines, session = replay(others, me, CFG, FakeASR(lambda a: next(texts)))
    assert [(l["speaker"], l["text"]) for l in sorted(lines, key=lambda l: l["t"])] == [
        (OTHERS, "what is the status of the ticket"), (ME, "it is almost done")]


def test_session_drops_echo_of_others():
    others = np.concatenate([speechlike(4.0, 7), np.zeros(2 * SAMPLE_RATE, np.float32)])
    me = leak(others)
    lines, session = replay(others, me, CFG, FakeASR())
    assert all(l["speaker"] == OTHERS for l in lines)
    assert session.stats.echo_dropped_chunks >= 1


def test_session_filters_hallucination():
    asr = FakeASR(lambda a: "Thanks for watching!")
    lines, session = replay(speechlike(3.0, 8), None, CFG, asr)
    assert lines == [] and session.stats.stage2_dropped == 1


def test_session_async_worker_flushes_on_close():
    got = []
    s = LiveSession(CFG, FakeASR(), got.append, sync=False)
    for t, b in blocks(speechlike(3.0, 9)):
        s.feed(OTHERS, 1000 + t, b)
    s.close()
    assert len(got) == 1 and got[0]["speaker"] == OTHERS
