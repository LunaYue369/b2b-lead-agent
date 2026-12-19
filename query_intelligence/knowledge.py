"""What the planner is shown before drafting queries: what to avoid, what exists, whom it found."""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from discovery.normalize import term_pattern
from models import KnownQuery, LeadHit, LeadStatus, QueryTotals, normalize_query_text

DEFAULT_KNOWLEDGE_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "query_knowledge.yaml"

_MAX_KNOWN_QUERIES = 12

_TOPIC_GAP = re.compile(r"[\s\-]+")

_MIN_HEAD_CHARS = 2

_EXAMPLES_PER_QUERY = 2

_NO_SCORE = -1


@dataclass(frozen=True)
class AvoidNote:
    """One piece of negative knowledge."""

    key: str
    scope: str
    statement: str
    source: str


def load_avoid(path: pathlib.Path | str = DEFAULT_KNOWLEDGE_PATH) -> tuple[AvoidNote, ...]:
    """Read the avoid section of config/query_knowledge.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["avoid"]

    return tuple(
        AvoidNote(
            key=str(item["key"]),
            scope=str(item["scope"]),
            statement=" ".join(str(item["statement"]).split()),
            source=" ".join(str(item["source"]).split()),
        )
        for item in raw
    )


def _head_word(topic: str) -> str:
    words = [word for word in _TOPIC_GAP.split(topic.strip()) if word]

    if len(words) < 2:
        return ""

    head = words[-1]
    return head if len(head) >= _MIN_HEAD_CHARS else ""


def pick_relevant(
    queries: Sequence[KnownQuery], topics: Sequence[str]
) -> list[tuple[KnownQuery, tuple[tuple[str, str, str], ...]]]:
    """Pick the existing queries that touch the topics of this request."""
    relevant = []
    for query in queries:
        matched = _by_topics(query, topics)

        if not matched:
            matched = _by_text(query, topics)

        if matched:
            relevant.append((query, matched))

    relevant.sort(
        key=lambda row: (
            -_count(row[1], "topics"),
            -_count(row[1], "text"),
            -_count(row[1], "head"),
            row[0].query_id,
        )
    )
    return relevant[:_MAX_KNOWN_QUERIES]


def _count(matched: Sequence[tuple[str, str, str]], kind: str) -> int:
    return sum(1 for _, _, how in matched if how == kind)


def _by_topics(query: KnownQuery, topics: Sequence[str]) -> tuple[tuple[str, str, str], ...]:
    stored = {normalize_query_text(topic) for topic in query.topics}

    return tuple((topic, topic, "topics") for topic in topics if normalize_query_text(topic) in stored)


def _by_text(query: KnownQuery, topics: Sequence[str]) -> tuple[tuple[str, str, str], ...]:
    exact: list[tuple[str, str, str]] = []
    via_head: list[tuple[str, str, str]] = []

    for topic in topics:
        if term_pattern(topic).search(query.text):
            exact.append((topic, topic, "text"))
            continue

        head = _head_word(topic)
        if head and term_pattern(head).search(query.text):
            via_head.append((topic, head, "head"))

    return tuple(exact + via_head)


def build_knowledge(
    *,
    avoid: Sequence[AvoidNote],
    topics: Sequence[str],
    relevant: Sequence[tuple[KnownQuery, tuple[tuple[str, str, str], ...]]],
    totals: Mapping[int, QueryTotals],
    hits: Sequence[LeadHit],
) -> dict[str, Any]:
    """Assemble the pieces into a plain dictionary that fits in graph state."""
    by_query: dict[int, dict[int, LeadHit]] = {}
    for hit in hits:
        by_query.setdefault(hit.query_id, {}).setdefault(hit.lead_id, hit)

    known_queries = []
    for query, matched in relevant:
        total = totals.get(query.query_id, QueryTotals(0, 0, 0, 0, 0))

        found = list(by_query.get(query.query_id, {}).values())
        known_queries.append(
            {
                "id": query.query_id,
                "text": query.text,
                "matched_topics": [
                    {"topic": topic, "matched": word, "how": how} for topic, word, how in matched
                ],
                "topics": list(query.topics),
                "pool": query.pool.value,
                "cadence_days": query.cadence_days,
                "is_active": query.is_active,
                "last_run_at": query.last_run_at.date().isoformat() if query.last_run_at else "",
                "executions": total.executions,
                "unique_companies": total.unique_companies,
                "novel_leads": total.novel_leads,
                "qualified_leads": total.qualified_leads,
                "leads": {
                    "total": len(found),
                    "excluded": sum(1 for hit in found if hit.status is LeadStatus.EXCLUDED),
                    "in_cooldown": sum(1 for hit in found if hit.in_cooldown),
                    "examples": [_as_example(hit) for hit in _pick_examples(found)],
                },
            }
        )

    return {
        "avoid": [
            {"key": note.key, "scope": note.scope, "statement": note.statement, "source": note.source}
            for note in avoid
        ],
        "topics_searched": list(topics),
        "known_queries": known_queries,
        "known_lead_total": len({hit.lead_id for hit in hits}),
    }


def _pick_examples(found: Sequence[LeadHit]) -> list[LeadHit]:
    excluded = sorted((hit for hit in found if hit.status is LeadStatus.EXCLUDED), key=_by_score_then_id)
    others = sorted((hit for hit in found if hit.status is not LeadStatus.EXCLUDED), key=_by_score_then_id)

    first = [bucket[0] for bucket in (excluded, others) if bucket]
    leftover = sorted(excluded[1:] + others[1:], key=_by_score_then_id)

    return (first + leftover)[:_EXAMPLES_PER_QUERY]


def _by_score_then_id(hit: LeadHit) -> tuple[int, int]:
    return (-(hit.score if hit.score is not None else _NO_SCORE), hit.lead_id)


def _as_example(hit: LeadHit) -> dict[str, Any]:
    return {
        "lead_id": hit.lead_id,
        "name": hit.display_name,
        "status": hit.status.value,
        "score": hit.score if hit.score is not None else 0,
    }
