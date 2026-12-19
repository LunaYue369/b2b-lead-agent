"""The three hops: RawSignal to Signal, Signal to Candidates, Candidates to one CompanyCluster per company."""

from __future__ import annotations

import functools
import hashlib
import re
import unicodedata
from collections.abc import Iterable

from models import (
    Candidate,
    CompanyCluster,
    CompanyRef,
    LeadType,
    RawSignal,
    Signal,
    normalize_company_name,
)

_WHITESPACE = re.compile(r"\s+")

_INVISIBLE = re.compile(r"[​-‏‪-‮⁠﻿]")


def content_hash(text: str) -> str:
    """Digest of a post body, used to spot the same text posted by different accounts."""
    s = unicodedata.normalize("NFKC", text)

    s = _INVISIBLE.sub("", s)

    s = _WHITESPACE.sub(" ", s).strip()

    s = s.lower()

    return hashlib.md5(s.encode("utf-8")).hexdigest()


_TOKENS = re.compile(r'("[^"]+"|\bAND\b|\bOR\b|\bNOT\b|[()])')


def _query_terms(query_search: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    relevant: list[str] = []
    excluded: list[str] = []

    depth = 0
    negated_groups: list[int] = []
    pending_not = False
    bare_negated = False

    for piece in _TOKENS.split(query_search):
        chunk = piece.strip()
        if not chunk:
            continue

        if chunk == "NOT":
            if pending_not:
                raise ValueError(f"two NOTs in a row: {query_search!r}")
            pending_not = True
            bare_negated = False
            continue

        if chunk in ("AND", "OR"):
            if pending_not:
                raise ValueError(f"NOT is directly followed by {chunk}: {query_search!r}")
            if chunk == "OR" and bare_negated:
                raise ValueError(
                    "an excluded term is directly followed by OR, so it is unclear what is excluded: "
                    f"{query_search!r}. "
                    f"To exclude several terms write NOT (a OR b)"
                )
            bare_negated = False
            continue

        if chunk == "(":
            depth += 1
            if pending_not:
                negated_groups.append(depth)
                pending_not = False
            bare_negated = False
            continue

        if chunk == ")":
            if negated_groups and negated_groups[-1] == depth:
                negated_groups.pop()
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced parentheses: {query_search!r}")
            bare_negated = False
            continue

        term = chunk[1:-1].strip() if chunk.startswith('"') else chunk
        if not term:
            continue

        target = excluded if (pending_not or negated_groups) else relevant
        bare_negated = pending_not
        pending_not = False
        if term not in target:
            target.append(term)

    if pending_not:
        raise ValueError(f"no term after NOT: {query_search!r}")
    if depth != 0:
        raise ValueError(f"unbalanced parentheses: {query_search!r}")

    if not relevant:
        raise ValueError(f"no search terms could be parsed from the query: {query_search!r}")

    return tuple(relevant), tuple(excluded)


_TERM_GAP = re.compile(r"[\s\-]+")


@functools.lru_cache(maxsize=512)
def term_pattern(term: str) -> re.Pattern[str]:
    """Compile one query term into the regex that finds it in a post body."""
    words = [re.escape(w) for w in _TERM_GAP.split(term) if w]
    body = r"[\s\-]+".join(words)
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", re.IGNORECASE)


def matched_terms(text: str, query_search: str) -> tuple[str, ...]:
    """Which terms of the query really appear in the body."""
    terms, _excluded = _query_terms(query_search)

    return tuple(term for term in terms if term_pattern(term).search(text))


def to_signal(raw: RawSignal) -> Signal:
    """First hop: add the derived fields to a RawSignal."""
    full_text = "\n".join(raw.quotable_texts)

    hashed = content_hash(full_text)

    terms = matched_terms(full_text, raw.query_search)

    own_relevant = bool(matched_terms(raw.text, raw.query_search)) or bool(raw.mentioned_companies)
    if raw.reposted_from is not None and not own_relevant:
        fact = content_hash(raw.reposted_from.text)
    else:
        fact = content_hash(raw.text)

    return Signal.from_raw(raw, content_hash=hashed, matched_terms=terms, fact_hash=fact)


_EMPLOYER_MARKER = re.compile(r"(?:\bat\b|(?<!\S)@)", re.IGNORECASE)

_SEGMENT_END = re.compile(r"\s*(?:\||·|•|,|;|\n| - |｜)")

_HARD_SEGMENT_END = re.compile(r"\s*(?:\||·|•|\n| - |｜)")

_PLACEHOLDER_NAMES = frozenset(
    {
        "stealth",
        "stealth startup",
        "stealth mode",
        "stealth mode startup",
        "self employed",
        "selfemployed",
        "freelance",
        "freelancer",
        "independent",
        "independent consultant",
        "independent contractor",
        "various",
        "various companies",
        "confidential",
        "home",
        "retired",
        "unemployed",
        "myself",
        "my own business",
        "n a",
        "none",
        "tbd",
    }
)

_MAX_NAME_WORDS = 6

_MIN_NAME_CHARS = 2

_LOWERCASE_LEADERS = frozenset(
    {"the", "a", "an", "my", "our", "his", "her", "their", "this", "that", "these", "those"}
)

_IDIOM_AFTER_MARKER = frozenset({"large", "heart", "scale"})


_LEGAL_SUFFIX_TOKENS = frozenset(
    {
        "inc",
        "inc.",
        "ltd",
        "ltd.",
        "llc",
        "l.l.c.",
        "gmbh",
        "corp",
        "corp.",
        "corporation",
        "pte",
        "pte.",
        "pty",
        "plc",
        "bv",
        "b.v.",
        "nv",
        "n.v.",
        "sdn",
        "bhd",
        "srl",
        "s.r.l.",
        "spa",
        "s.p.a.",
        "oyj",
        "aps",
    }
)


def _name_after_marker(headline: str) -> str | None:
    marker = _EMPLOYER_MARKER.search(headline)
    if marker is None:
        return None

    tail = headline[marker.end() :]
    end = _SEGMENT_END.search(tail)
    return (tail[: end.start()] if end else tail).strip()


def _name_before_legal_suffix(headline: str) -> str | None:
    segment = _HARD_SEGMENT_END.split(headline)[0].strip()
    tokens = segment.split()

    for i, token in enumerate(tokens):
        if token.lower().strip(",") not in _LEGAL_SUFFIX_TOKENS:
            continue

        parts: list[str] = []
        j = i - 1
        while j >= 1 and tokens[j][:1].isupper():
            parts.insert(0, tokens[j])
            j -= 1

        if parts:
            return " ".join([*parts, tokens[i]]).strip(",")

    return None


def company_from_headline(headline: str) -> CompanyRef | None:
    """Fallback: parse the author's company out of a personal headline."""
    candidate = _name_after_marker(headline) or _name_before_legal_suffix(headline)
    if candidate is None:
        return None

    normalized = normalize_company_name(candidate)

    if not normalized:
        return None

    if len(normalized) < _MIN_NAME_CHARS:
        return None

    first_word = candidate.split()[0] if candidate.split() else ""
    if first_word in _LOWERCASE_LEADERS:
        return None

    if normalized in _PLACEHOLDER_NAMES:
        return None

    if normalized in _IDIOM_AFTER_MARKER:
        return None

    if len(normalized.split()) > _MAX_NAME_WORDS:
        return None

    if not any(ch.isalpha() for ch in normalized):
        return None

    return CompanyRef(
        name=candidate,
        linkedin_company_id=None,
        linkedin_url=None,
        domain=None,
    )


def _employer_candidate(
    signal: Signal,
    *,
    company: CompanyRef | None,
    headline: str,
    from_company: LeadType,
    from_headline: LeadType,
) -> list[Candidate]:
    if company is not None:
        return [Candidate(company=company, lead_type=from_company, signal=signal)]

    from_text = company_from_headline(headline)
    if from_text is None:
        return []

    return [Candidate(company=from_text, lead_type=from_headline, signal=signal)]


def to_candidates(signal: Signal) -> tuple[Candidate, ...]:
    """Second hop: expand one signal into every company it points to."""
    out: list[Candidate] = []

    out += _employer_candidate(
        signal,
        company=signal.actor_company,
        headline=signal.actor_headline,
        from_company=LeadType.AUTHOR,
        from_headline=LeadType.HEADLINE,
    )

    out += [
        Candidate(company=company, lead_type=LeadType.MENTIONED, signal=signal)
        for company in signal.mentioned_companies
    ]

    if signal.reposted_from is not None:
        original = signal.reposted_from

        out += _employer_candidate(
            signal,
            company=original.actor_company,
            headline=original.actor_headline,
            from_company=LeadType.REPOST_AUTHOR,
            from_headline=LeadType.REPOST_HEADLINE,
        )

        out += [
            Candidate(company=company, lead_type=LeadType.REPOST_MENTIONED, signal=signal)
            for company in original.mentioned_companies
        ]

    return tuple(out)


def to_clusters(candidates: Iterable[Candidate]) -> tuple[CompanyCluster, ...]:
    """Third hop: merge candidates by company identity into one cluster each."""
    clusters: dict[tuple[str, str], CompanyCluster] = {}

    for candidate in candidates:
        key = candidate.company.identity_key

        cluster = clusters.get(key)
        if cluster is None:
            clusters[key] = CompanyCluster(ref=candidate.company, candidates=[candidate])
            continue

        cluster.ref = cluster.ref.merge(candidate.company)

        cluster.candidates.append(candidate)

    _absorb_weak_into_strong(clusters)

    return tuple(clusters.values())


def _absorb_weak_into_strong(clusters: dict[tuple[str, str], CompanyCluster]) -> None:
    by_name: dict[str, list[tuple[str, str]]] = {}
    for key, cluster in clusters.items():
        if key[0] == "name":
            continue

        if key[0] != "li_id":
            raise ValueError(
                f"identity tier other than li_id and name: {key!r}. "
                f"_absorb_weak_into_strong does not handle it, so in-run merging would silently miss it"
            )

        name = normalize_company_name(cluster.ref.name)
        if name:
            by_name.setdefault(name, []).append(key)

    absorbed: list[tuple[str, str]] = []
    for key, weak in clusters.items():
        if key[0] != "name":
            continue

        matches = by_name.get(key[1], [])
        if len(matches) != 1:
            continue

        strong = clusters[matches[0]]
        strong.candidates.extend(weak.candidates)
        absorbed.append(key)

    for key in absorbed:
        del clusters[key]
