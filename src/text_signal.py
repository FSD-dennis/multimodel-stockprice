from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")

POSITIVE_WORDS = {
    "strong",
    "growth",
    "improved",
    "outperform",
    "efficient",
    "record",
    "opportunity",
    "momentum",
    "resilient",
    "confidence",
    "profit",
    "expansion",
}

NEGATIVE_WORDS = {
    "weak",
    "decline",
    "pressure",
    "uncertain",
    "risk",
    "volatile",
    "headwind",
    "loss",
    "slower",
    "challenging",
    "constrained",
    "downturn",
}

UNCERTAINTY_WORDS = {
    "may",
    "might",
    "could",
    "uncertain",
    "approximately",
    "potential",
    "likely",
    "possible",
    "estimate",
    "assume",
    "subject",
}

CONFIDENCE_WORDS = {
    "will",
    "confident",
    "committed",
    "expect",
    "certain",
    "delivered",
    "achieved",
    "solid",
    "disciplined",
    "execute",
}

FORWARD_GUIDANCE_WORDS = {
    "guidance",
    "outlook",
    "next quarter",
    "next year",
    "forecast",
    "future",
    "pipeline",
    "plan",
    "expects",
    "target",
}


@dataclass(frozen=True)
class TextFeatures:
    sentiment_score: float
    uncertainty_score: float
    confidence_score: float
    forward_guidance_score: float
    positive_rate: float
    negative_rate: float
    token_count: int


class TextExtractor(Protocol):
    def extract_text_features(self, raw_text: str) -> dict[str, float | int]:
        ...


class LexiconExtractor:
    def extract_text_features(self, raw_text: str) -> dict[str, float | int]:
        return extract_text_features(raw_text)


class LLMExtractor:
    def __init__(self, model_name: str = "free-tier-placeholder") -> None:
        self.model_name = model_name

    def extract_text_features(self, raw_text: str) -> dict[str, float | int]:
        raise NotImplementedError(
            "LLMExtractor is a stub for swappable API integrations. "
            "Keep output schema equal to extract_text_features()."
        )


def _tokenize(raw_text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(raw_text)]


def _phrase_count(text_lower: str, phrases: set[str]) -> int:
    return sum(text_lower.count(phrase) for phrase in phrases)


def _safe_rate(count: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(count) / float(denominator)


def extract_text_features(raw_text: str) -> dict[str, float | int]:
    text = raw_text or ""
    tokens = _tokenize(text)
    token_count = len(tokens)
    token_set_counts: dict[str, int] = {}

    for token in tokens:
        token_set_counts[token] = token_set_counts.get(token, 0) + 1

    positive = sum(token_set_counts.get(word, 0) for word in POSITIVE_WORDS)
    negative = sum(token_set_counts.get(word, 0) for word in NEGATIVE_WORDS)
    uncertainty = sum(token_set_counts.get(word, 0) for word in UNCERTAINTY_WORDS)
    confidence = sum(token_set_counts.get(word, 0) for word in CONFIDENCE_WORDS)

    text_lower = text.lower()
    forward_phrase_hits = _phrase_count(text_lower, FORWARD_GUIDANCE_WORDS)

    sentiment = _safe_rate(positive - negative, token_count)

    features = TextFeatures(
        sentiment_score=sentiment,
        uncertainty_score=_safe_rate(uncertainty, token_count),
        confidence_score=_safe_rate(confidence, token_count),
        forward_guidance_score=_safe_rate(forward_phrase_hits, max(token_count // 10, 1)),
        positive_rate=_safe_rate(positive, token_count),
        negative_rate=_safe_rate(negative, token_count),
        token_count=token_count,
    )

    return {
        "sentiment_score": features.sentiment_score,
        "uncertainty_score": features.uncertainty_score,
        "confidence_score": features.confidence_score,
        "forward_guidance_score": features.forward_guidance_score,
        "positive_rate": features.positive_rate,
        "negative_rate": features.negative_rate,
        "text_token_count": features.token_count,
    }
