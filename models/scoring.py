"""Scoring types. The LLM fills only the judgement dimensions; everything computable is computed in code."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from models.signal import CompanyCluster


class AssessmentProblem(StrEnum):
    """The ways the model's answer for one company can fail validation."""

    SCORE_OUT_OF_RANGE = "score_out_of_range"

    EMPTY_ANALYSIS = "empty_analysis"

    FABRICATED_QUOTE = "fabricated_quote"

    NO_QUOTE = "no_quote"


@dataclass(frozen=True)
class LlmAssessment:
    """The part only the LLM fills. Each dimension is 0-10."""

    icp_fit: int
    signal_strength: int
    seniority: int

    moq_fit: int

    analysis: str
    evidence_quotes: tuple[str, ...]

    evidence_means: str = ""

    @property
    def off_category(self) -> bool:
        return self.icp_fit == 0


@dataclass(frozen=True)
class DeterministicScores:
    """The part computed by code, out of the LLM's reach. Each dimension is 0-10."""

    recency: int
    reachability: int
    corroboration: int


@dataclass(frozen=True)
class Assessment:
    """The full verdict on one company: four LLM dimensions, three code dimensions, weighted total."""

    llm: LlmAssessment
    det: DeterministicScores
    score: int


_TYPOGRAPHIC = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)


def _fold(text: str) -> tuple[str, list[int]]:
    out: list[str] = []
    index: list[int] = []

    prev_space = False

    for i, char in enumerate(text):
        if char.isspace():
            if prev_space:
                continue
            out.append(" ")
            index.append(i)
            prev_space = True
            continue

        prev_space = False
        for folded in unicodedata.normalize("NFKC", char.translate(_TYPOGRAPHIC)).casefold():
            out.append(folded)
            index.append(i)

    return "".join(out), index


_QUOTE_EDGE = " \t\r\n.,;:!?\"'“”‘’（）()[]【】《》…—-"


def locate_quote(quote: str, cluster: CompanyCluster) -> str | None:
    """Find a quote in the cluster's source text and return the verbatim span, or None."""
    sources = [t for s in cluster.signals for t in s.quotable_texts]
    sources += [h for s in cluster.signals for h in s.quotable_headlines]
    found = find_quote(quote, sources)
    return found[1] if found else None


def find_quote(quote: str, texts: list[str]) -> tuple[int, str] | None:
    """Find a quote in several texts; returns which text and the matching span."""
    trimmed = quote.strip(_QUOTE_EDGE)
    if not trimmed:
        return None

    needle, _ = _fold(trimmed)
    if not needle:
        return None

    for i, text in enumerate(texts):
        if trimmed in text:
            return i, trimmed

        haystack, index = _fold(text)
        at = haystack.find(needle)
        if at == -1:
            continue

        start = index[at]
        end = index[at + len(needle) - 1] + 1
        return i, text[start:end]

    return None


def unverified_quotes(assessment: LlmAssessment, cluster: CompanyCluster) -> list[str]:
    """Quotes that cannot be found in the source text. Non-empty means hallucination."""
    return [q for q in assessment.evidence_quotes if locate_quote(q, cluster) is None]
