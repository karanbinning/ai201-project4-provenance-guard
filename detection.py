"""Detection signals for Provenance Guard.

Two genuinely independent signals classify a piece of text:

  1. LLM signal (Groq, llama-3.3-70b-versatile) — a *semantic* read. Asks a
     strong model to judge, holistically, how likely the text was AI-generated.
     Captures coherence, register, and the hard-to-quantify "feel" of a piece.
     Blind spot: opaque, non-deterministic-ish, and can be fooled by lightly
     edited AI text; also reflects the model's own biases.

  2. Stylometric signal — a *structural* read. Pure-Python statistics over the
     surface form of the text (sentence-length burstiness, AI-cliché connector
     density, casual-marker rate). AI prose tends to be uniform and polished;
     human prose is bursty and irregular.
     Blind spot: punishes formal/academic human writing and rewards casual AI
     output; unreliable on very short text and on poetry / heavy repetition.

Each signal returns a float in [0, 1] where 1.0 == "looks AI-generated".
"""

from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
#  Shared text utilities
# --------------------------------------------------------------------------- #

_SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")
_WORD = re.compile(r"[A-Za-z']+")

# Connectors / phrases that show up disproportionately in LLM prose.
_AI_CLICHES = (
    "furthermore", "moreover", "in conclusion", "it is important to note",
    "it is worth noting", "delve", "tapestry", "navigate the complexities",
    "in today's world", "plays a crucial role", "plays a vital role",
    "a testament to", "when it comes to", "in the realm of", "paradigm shift",
    "multifaceted", "underscores", "fosters", "leveraging", "robust",
)

# Markers of casual, off-the-cuff human writing.
_CASUAL_MARKERS = (
    "honestly", "lol", "tbh", "gonna", "wanna", "kinda", "sorta", "yeah",
    "ok ", "okay", "idk", "imo", "ngl", "like,", "...", "??", "!!",
)
_CONTRACTION = re.compile(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _scale(value: float, ai_end: float, human_end: float) -> float:
    """Map ``value`` to [0,1] AI-ness.

    ``ai_end`` is the value that should read as fully AI (-> 1.0) and
    ``human_end`` the value that should read as fully human (-> 0.0). Works in
    either direction (ai_end may be lower or higher than human_end).
    """
    if ai_end == human_end:
        return 0.5
    frac = (value - human_end) / (ai_end - human_end)
    return _clamp(frac)


# --------------------------------------------------------------------------- #
#  Signal 2: stylometric heuristics (pure Python)
# --------------------------------------------------------------------------- #

@dataclass
class StyloResult:
    score: float                       # combined AI-ness in [0,1]
    metrics: dict = field(default_factory=dict)
    reliable: bool = True              # False for very short text
    word_count: int = 0


def stylometric_signal(text: str) -> StyloResult:
    """Structural read of the text. Returns AI-ness in [0,1]."""
    words = _words(text)
    sentences = _sentences(text)
    wc = len(words)

    if wc < 5 or not sentences:
        # Not enough text to say anything structural.
        return StyloResult(score=0.5, metrics={}, reliable=False, word_count=wc)

    # --- Metric A: sentence-length burstiness ------------------------------ #
    # Humans vary sentence length a lot; AI is uniform. We use the coefficient
    # of variation (std / mean) of per-sentence word counts. Low CV -> AI.
    sent_lengths = [len(_words(s)) for s in sentences]
    if len(sent_lengths) >= 2 and statistics.mean(sent_lengths) > 0:
        cv = statistics.pstdev(sent_lengths) / statistics.mean(sent_lengths)
    else:
        cv = 0.0
    # CV <= 0.20 reads fully AI; CV >= 0.70 reads fully human.
    burstiness_ai = _scale(cv, ai_end=0.20, human_end=0.70)

    # --- Metric B: AI-cliché connector density ----------------------------- #
    lowered = text.lower()
    cliche_hits = sum(lowered.count(p) for p in _AI_CLICHES)
    cliche_rate = cliche_hits / max(1, wc) * 100  # hits per 100 words
    # 0 hits -> 0.0; ~2 hits/100 words -> fully AI.
    cliche_ai = _scale(cliche_rate, ai_end=2.0, human_end=0.0)

    # --- Metric C: casual-marker / contraction rate ------------------------ #
    casual_hits = sum(lowered.count(m) for m in _CASUAL_MARKERS)
    casual_hits += len(_CONTRACTION.findall(text))
    casual_rate = casual_hits / max(1, wc) * 100
    # Lots of casual markers -> human (low AI-ness). 0 -> 1.0 AI, 3/100 -> 0.0.
    casual_ai = _scale(casual_rate, ai_end=0.0, human_end=3.0)

    # --- Combine ----------------------------------------------------------- #
    # Burstiness is the most reliable structural cue, so it gets the most weight.
    score = _clamp(0.45 * burstiness_ai + 0.30 * cliche_ai + 0.25 * casual_ai)

    metrics = {
        "sentence_count": len(sentences),
        "sentence_length_cv": round(cv, 3),
        "burstiness_ai_score": round(burstiness_ai, 3),
        "ai_cliche_hits": cliche_hits,
        "cliche_ai_score": round(cliche_ai, 3),
        "casual_marker_hits": casual_hits,
        "casual_ai_score": round(casual_ai, 3),
    }
    # Short passages (<40 words) are statistically thin — flag as less reliable.
    reliable = wc >= 40
    return StyloResult(score=round(score, 4), metrics=metrics,
                       reliable=reliable, word_count=wc)


# --------------------------------------------------------------------------- #
#  Signal 1: Groq LLM classification
# --------------------------------------------------------------------------- #

@dataclass
class LLMResult:
    score: float           # AI-ness in [0,1]
    reasoning: str = ""
    ok: bool = True        # False if the API was unavailable / errored
    model: str = "llama-3.3-70b-versatile"


_LLM_PROMPT = """You are an expert forensic analyst for AI-generated text. \
Assess how likely the following passage was generated by a large language model \
(as opposed to written by a human).

Consider semantic coherence, register, originality of phrasing, and the presence \
of generic "model voice". Do NOT penalize formal or non-native human writing \
simply for being polished — many humans write formally.

Respond with ONLY a JSON object, no prose, in exactly this shape:
{{"ai_probability": <float 0.0-1.0>, "reasoning": "<one short sentence>"}}

ai_probability = 0.0 means certainly human, 1.0 means certainly AI-generated.

PASSAGE:
\"\"\"
{text}
\"\"\""""


def llm_signal(text: str) -> LLMResult:
    """Semantic read via Groq. Degrades gracefully if the API is unavailable."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return LLMResult(score=0.5, reasoning="GROQ_API_KEY not set; "
                         "LLM signal unavailable.", ok=False)
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system",
                 "content": "You output only valid JSON."},
                {"role": "user", "content": _LLM_PROMPT.format(text=text)},
            ],
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
        prob = _clamp(float(data.get("ai_probability", 0.5)))
        reasoning = str(data.get("reasoning", ""))[:300]
        return LLMResult(score=round(prob, 4), reasoning=reasoning, ok=True)
    except Exception as exc:  # network, parse, auth — fail soft, stay honest
        return LLMResult(score=0.5,
                         reasoning=f"LLM signal error: {type(exc).__name__}",
                         ok=False)
