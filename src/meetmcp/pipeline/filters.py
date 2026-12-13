"""Hallucination filters (paper IV-D) and text-level echo removal (IV-C)."""

from __future__ import annotations

import re
from collections import Counter

from ..config import Config

# Stock phrases typical of video subtitles that Whisper emits on silence/noise.
STOCK_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "thank you so much for watching",
    "thanks for listening",
    "please subscribe",
    "subscribe to my channel",
    "subscribe to the channel",
    "like and subscribe",
    "don't forget to subscribe",
    "see you in the next video",
    "see you next time",
    "subtitles by",
    "captions by",
    "transcribed by",
    "translated by",
    "amara.org",
    "www.",
    ".com",
    "copyright",
    "all rights reserved",
)

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


# -- Stage 1: Whisper's own scores ---------------------------------------

def stage1_drop(seg: dict, cfg: Config) -> str | None:
    """Return a reason if Whisper's confidence/compression mark it as bad."""
    if seg.get("compression_ratio", 0.0) > cfg.compression_ratio_max:
        return "compression_ratio"
    if seg.get("avg_logprob", 0.0) < cfg.logprob_min and seg.get("no_speech_prob", 0.0) > cfg.no_speech_max:
        return "low_confidence_no_speech"
    return None


# -- Stage 2: text-level rules -------------------------------------------

def stage2_drop(text: str) -> str | None:
    w = words(text)
    if not w:
        return "empty"

    # (i) a sentence of >= 3 words occurs >= 3 times
    sentences = [" ".join(words(s)) for s in re.split(r"[.!?]+", text)]
    counts = Counter(s for s in sentences if len(s.split()) >= 3)
    if counts and max(counts.values()) >= 3:
        return "repeated_sentence"

    # (ii) any six-word phrase occurs twice
    if len(w) >= 12:
        grams = Counter(tuple(w[i:i + 6]) for i in range(len(w) - 5))
        if max(grams.values()) >= 2:
            return "repeated_6gram"

    # (iii) long segment with few distinct words (alternating loops)
    if len(w) >= 12 and len(set(w)) / len(w) < 0.35:
        return "low_diversity"

    # (iv) short segment containing a subtitle stock phrase
    if len(w) <= 12:
        low = text.lower()
        for p in STOCK_PHRASES:
            if p in low:
                return "stock_phrase"
    return None


# -- Text-level echo removal ---------------------------------------------

def remove_text_echo(me_text: str, others_texts: list[str], cfg: Config) -> str | None:
    """Remove runs of Me words that also appear (>= min chars) in nearby Others lines.

    Returns the cleaned text, or None if the line should be discarded (words were
    removed and fewer than ``text_echo_min_words_left`` remain).
    """
    tokens = me_text.split()
    norm = [" ".join(words(t)) for t in tokens]
    others = [" " + " ".join(words(o)) + " " for o in others_texts if o.strip()]
    if not others or not tokens:
        return me_text

    remove = [False] * len(tokens)
    i = 0
    n = len(tokens)
    while i < n:
        if not norm[i]:
            i += 1
            continue
        best_j = i
        j = i + 1
        while j <= n:
            phrase = " ".join(x for x in norm[i:j] if x)
            if any(" " + phrase + " " in o for o in others):
                best_j = j
                j += 1
            else:
                break
        phrase = " ".join(x for x in norm[i:best_j] if x)
        if best_j > i and len(phrase) >= cfg.text_echo_min_chars:
            for k in range(i, best_j):
                remove[k] = True
            i = best_j
        else:
            i += 1

    if not any(remove):
        return me_text
    kept = [t for t, r in zip(tokens, remove) if not r]
    if len([t for t in kept if words(t)]) < cfg.text_echo_min_words_left:
        return None
    return " ".join(kept)
