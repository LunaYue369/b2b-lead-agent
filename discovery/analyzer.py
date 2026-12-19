"""LLM scoring, the only expensive step. The model fills four judgement dimensions; code computes the other
three.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import yaml

from discovery.prompts import (
    ANALYZER_SYSTEM,
    IDENTITY_DUPLICATED,
    IDENTITY_EXTRA,
    IDENTITY_INTRO,
    IDENTITY_MISSING,
    PROBLEM_HEADINGS,
    RETRY_INTRO,
)
from models import (
    Assessment,
    AssessmentProblem,
    CompanyCluster,
    DeterministicScores,
    LeadType,
    LlmAssessment,
    locate_quote,
)

DEFAULT_SCORING_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "scoring.yaml"
DEFAULT_FACTS_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "facts.json"


@dataclass(frozen=True)
class ScoringConfig:
    """config/scoring.yaml, flattened."""

    llm_weights: dict[str, int]
    det_weights: dict[str, int]
    recency_days: tuple[tuple[int, int], ...]
    corroboration_count: tuple[tuple[int, int], ...]
    reachability: dict[str, int]

    off_category_cap: int

    model: str
    max_tokens: int
    temperature: float
    content_retries: int
    identity_retries: int
    batch_size: int
    request_timeout_seconds: float

    max_unusable_batches: int


def load_scoring(path: pathlib.Path | str = DEFAULT_SCORING_PATH) -> ScoringConfig:
    """Read config/scoring.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))

    weights = raw["weights"]

    det = raw["deterministic"]

    llm = raw["llm"]

    return ScoringConfig(
        llm_weights=weights["llm"],
        det_weights=weights["det"],
        recency_days=tuple((row["max_age_days"], row["score"]) for row in det["recency_days"]),
        corroboration_count=tuple((row["min_count"], row["score"]) for row in det["corroboration_count"]),
        reachability=det["reachability"],
        off_category_cap=int(raw["off_category_cap"]),
        model=llm["model"],
        max_tokens=llm["max_tokens"],
        temperature=llm["temperature"],
        content_retries=llm["content_retries"],
        identity_retries=llm["identity_retries"],
        batch_size=llm["batch_size"],
        request_timeout_seconds=llm["request_timeout_seconds"],
        max_unusable_batches=int(llm["max_unusable_batches"]),
    )


def load_facts(path: pathlib.Path | str = DEFAULT_FACTS_PATH) -> dict[str, Any]:
    """Read config/facts.json: verifiable facts about the seller."""
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def _table_lookup(table: Sequence[tuple[int, int]], value: int, *, ascending: bool) -> int:
    for threshold, score in table:
        if (value <= threshold) if ascending else (value >= threshold):
            return score

    raise ValueError(f"lookup table does not cover {value}: {table}")


def deterministic_scores(
    cluster: CompanyCluster, *, config: ScoringConfig, now: datetime
) -> DeterministicScores:
    """The three dimensions computed by code. Pure: same input, same score."""
    newest = max(signal.event_at for signal in cluster.signals)

    age_days = max(0, (now - newest).days)

    recency = _table_lookup(config.recency_days, age_days, ascending=True)

    corroboration = _table_lookup(config.corroboration_count, cluster.corroboration, ascending=False)

    if cluster.ref.domain:
        reachability = config.reachability["has_domain"]
    elif cluster.ref.linkedin_url:
        reachability = config.reachability["has_linkedin_url"]
    else:
        reachability = config.reachability["name_only"]

    return DeterministicScores(recency=recency, reachability=reachability, corroboration=corroboration)


def weighted_score(llm: LlmAssessment, det: DeterministicScores, config: ScoringConfig) -> int:
    """Weight the seven dimensions into 0-100."""
    total_weight = sum(config.llm_weights.values()) + sum(config.det_weights.values())
    if total_weight != 100:
        raise ValueError(f"weights add up to {total_weight}, not 100. Fix config/scoring.yaml")

    points = (
        llm.icp_fit * config.llm_weights["icp_fit"]
        + llm.signal_strength * config.llm_weights["signal_strength"]
        + llm.seniority * config.llm_weights["seniority"]
        + llm.moq_fit * config.llm_weights["moq_fit"]
        + det.recency * config.det_weights["recency"]
        + det.reachability * config.det_weights["reachability"]
        + det.corroboration * config.det_weights["corroboration"]
    )
    score = points // 10

    if llm.off_category:
        return min(score, config.off_category_cap)

    return score


def company_key(cluster: CompanyCluster) -> str:
    """The key that names one company inside a batch."""
    kind, value = cluster.ref.identity_key

    return f"{kind}:{value}"


def _evidence_item(
    *, posted_at: datetime, speaker: str, headline: str, text: str, channels: set[LeadType]
) -> dict[str, Any]:
    return {
        "posted_at": posted_at.date().isoformat(),
        "speaker": speaker,
        "speaker_headline": headline,
        "speaker_is_this_company": any(channel.is_first_person for channel in channels),
        "text": text[:1200],
    }


def _brief(cluster: CompanyCluster) -> dict[str, Any]:
    channels: dict[tuple[str, str], set[LeadType]] = {}
    for candidate in cluster.candidates:
        channels.setdefault(candidate.signal.row_key, set()).add(candidate.lead_type)

    evidence: list[dict[str, Any]] = []
    for signal in cluster.signals:
        here = channels[signal.row_key]

        evidence.append(
            _evidence_item(
                posted_at=signal.observed_at,
                speaker=signal.actor_name,
                headline=signal.actor_headline,
                text=signal.text,
                channels={c for c in here if not c.is_from_original_post},
            )
        )

        if signal.reposted_from is not None:
            evidence.append(
                _evidence_item(
                    posted_at=signal.event_at,
                    speaker=signal.reposted_from.actor_name,
                    headline=signal.reposted_from.actor_headline,
                    text=signal.reposted_from.text,
                    channels={c for c in here if c.is_from_original_post},
                )
            )

    return {
        "company_key": company_key(cluster),
        "company_name": cluster.ref.name,
        "found_via": sorted({str(c.lead_type) for c in cluster.candidates}),
        "independent_facts": cluster.corroboration,
        "evidence": evidence,
    }


def build_messages(
    clusters: Sequence[CompanyCluster], facts: dict[str, Any], *, retry_note: str = ""
) -> list[dict[str, str]]:
    """Build the request messages for one batch. Pure, so the prompt can be inspected offline."""
    payload = {
        "COMPANY FACTS (the only hard numbers you may cite about the ODM company)": facts,
        "candidates": [_brief(c) for c in clusters],
    }

    user = json.dumps(payload, ensure_ascii=False, indent=1)

    if retry_note:
        user = f"{user}\n\n{retry_note}"

    return [
        {"role": "system", "content": ANALYZER_SYSTEM},
        {"role": "user", "content": user},
    ]


RESPONSE_SCHEMA: dict[str, Any] = {
    "name": "lead_assessments",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["assessments"],
        "properties": {
            "assessments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "company_key",
                        "icp_fit",
                        "signal_strength",
                        "seniority",
                        "moq_fit",
                        "analysis",
                        "evidence_means",
                        "evidence_quotes",
                    ],
                    "properties": {
                        "company_key": {"type": "string"},
                        "icp_fit": {"type": "integer"},
                        "signal_strength": {"type": "integer"},
                        "seniority": {"type": "integer"},
                        "moq_fit": {"type": "integer"},
                        "analysis": {"type": "string"},
                        "evidence_means": {"type": "string"},
                        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
                    },
                },
            }
        },
    },
}

_DIMENSIONS = ("icp_fit", "signal_strength", "seniority", "moq_fit")


@dataclass(frozen=True)
class Complaint:
    """What exactly was wrong with the model's answer for one company; fed back verbatim on retry."""

    kind: AssessmentProblem
    detail: str


class BatchIdentityMismatch(ValueError):
    """The companies the model answered for do not match the batch it was given."""

    def __init__(self, missing: list[str], extra: list[str], duplicated: list[str]) -> None:
        self.missing = missing
        self.extra = extra
        self.duplicated = duplicated
        super().__init__(
            f"the model answered the wrong set of companies: missing {missing[:5]}, extra {extra[:5]}, "
            f"duplicated {duplicated[:5]}"
        )


class LlmCallFailed(RuntimeError):
    """No usable answer came back for this batch."""

    def __init__(self, company_keys: list[str], reason: str, *, status_code: int | None = None) -> None:
        self.company_keys = company_keys
        self.reason = reason
        self.status_code = status_code
        where = f" (HTTP {status_code})" if status_code is not None else ""
        super().__init__(f"{reason}{where}. This batch had {len(company_keys)} companies: {company_keys[:5]}")


class LlmRequestFailed(LlmCallFailed):
    """The request itself failed: network, timeout, rate limit, quota or a 5xx."""


class LlmOutputUnusable(LlmCallFailed):
    """The request succeeded but the output of this batch cannot be used."""


def parse_assessments(
    payload: dict[str, Any], clusters: Sequence[CompanyCluster]
) -> tuple[dict[str, LlmAssessment], dict[str, list[Complaint]]]:
    """Turn the model's JSON into LlmAssessment and collect what it got wrong."""
    keys = [row["company_key"] for row in payload["assessments"]]

    wanted = {company_key(c) for c in clusters}

    counts = Counter(keys)
    missing = sorted(wanted - counts.keys())
    extra = sorted(counts.keys() - wanted)
    duplicated = sorted(key for key, n in counts.items() if n > 1)

    if missing or extra or duplicated:
        raise BatchIdentityMismatch(missing, extra, duplicated)

    out: dict[str, LlmAssessment] = {}
    complaints: dict[str, list[Complaint]] = {}

    for row in payload["assessments"]:
        key = row["company_key"]

        bad = [
            Complaint(AssessmentProblem.SCORE_OUT_OF_RANGE, f"{dim}={row[dim]}")
            for dim in _DIMENSIONS
            if not 0 <= row[dim] <= 10
        ]

        if not row["analysis"].strip():
            bad.append(Complaint(AssessmentProblem.EMPTY_ANALYSIS, "analysis was empty"))

        if not row["evidence_means"].strip():
            bad.append(Complaint(AssessmentProblem.EMPTY_ANALYSIS, "evidence_means was empty"))

        if bad:
            complaints[key] = bad
            continue

        out[key] = LlmAssessment(
            icp_fit=row["icp_fit"],
            signal_strength=row["signal_strength"],
            seniority=row["seniority"],
            moq_fit=row["moq_fit"],
            analysis=row["analysis"],
            evidence_quotes=tuple(row["evidence_quotes"]),
            evidence_means=row["evidence_means"],
        )
    return out, complaints


def _check_content(
    assessment: LlmAssessment, cluster: CompanyCluster
) -> tuple[LlmAssessment, list[Complaint]]:
    verified: list[str] = []
    fabricated: list[str] = []
    for quote in assessment.evidence_quotes:
        if not quote.strip():
            continue

        found = locate_quote(quote, cluster)
        (fabricated if found is None else verified).append(quote if found is None else found)

    out = [Complaint(AssessmentProblem.FABRICATED_QUOTE, quote) for quote in fabricated]

    if not fabricated and not verified:
        out.append(Complaint(AssessmentProblem.NO_QUOTE, "no verbatim quote survived the check"))

    return dataclasses.replace(assessment, evidence_quotes=tuple(verified)), out


def _retry_note(complaints: dict[str, list[Complaint]]) -> str:
    lines = [RETRY_INTRO]

    for kind, heading in PROBLEM_HEADINGS.items():
        rows = sorted(
            (key, complaint.detail)
            for key, items in complaints.items()
            for complaint in items
            if complaint.kind == kind
        )
        if not rows:
            continue

        lines.append("")
        lines.append(heading)
        lines.extend(f"  {key}: {detail!r}" for key, detail in rows)

    return "\n".join(lines)


def _identity_note(err: BatchIdentityMismatch) -> str:
    lines = [IDENTITY_INTRO]
    for heading, keys in (
        (IDENTITY_MISSING, err.missing),
        (IDENTITY_EXTRA, err.extra),
        (IDENTITY_DUPLICATED, err.duplicated),
    ):
        if not keys:
            continue
        lines.append(heading)
        lines.extend(f"  {key!r}" for key in keys)
    return "\n".join(lines)


def _call_model(
    clusters: Sequence[CompanyCluster],
    *,
    facts: dict[str, Any],
    config: ScoringConfig,
    client: Any,
    note: str,
) -> dict[str, Any]:
    keys = [company_key(c) for c in clusters]

    messages = build_messages(clusters, facts, retry_note=note)

    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": RESPONSE_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise LlmRequestFailed(
            keys,
            f"request failed: {type(err).__name__}: {err}",
            status_code=getattr(err, "status_code", None),
        ) from err

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise LlmOutputUnusable(
            keys,
            f"output cut off at max_tokens={config.max_tokens}. "
            f"Lower batch_size or raise max_tokens in config/scoring.yaml",
        )

    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise LlmOutputUnusable(keys, f"the model refused: {refusal}")

    content = choice.message.content
    if content is None:
        raise LlmOutputUnusable(keys, f"the model returned no content, finish_reason={choice.finish_reason}")

    try:
        return json.loads(content)
    except json.JSONDecodeError as err:
        raise LlmOutputUnusable(
            keys, f"the reply is not valid JSON: {err}. It starts with {content[:120]!r}"
        ) from err


def assess_batch(
    clusters: Sequence[CompanyCluster],
    *,
    facts: dict[str, Any],
    config: ScoringConfig,
    client: Any,
) -> tuple[dict[str, LlmAssessment], dict[str, list[str]]]:
    """Score one batch with the model, asking again only for the companies that failed checks."""
    if len(clusters) > config.batch_size:
        raise ValueError(
            f"got {len(clusters)} companies in one call, more than batch_size={config.batch_size}. Batching "
            "belongs in analyze"
        )
    if not clusters:
        return {}, {}

    by_key = {company_key(c): c for c in clusters}

    settled: dict[str, LlmAssessment] = {}
    pending: list[CompanyCluster] = list(clusters)
    note = ""

    identity_left = config.identity_retries
    content_left = config.content_retries

    max_calls = 1 + config.identity_retries + config.content_retries

    for _ in range(max_calls):
        payload = _call_model(pending, facts=facts, config=config, client=client, note=note)

        try:
            parsed, complaints = parse_assessments(payload, pending)
        except BatchIdentityMismatch as err:
            if identity_left == 0:
                raise
            identity_left -= 1
            note = _identity_note(err)
            continue

        for key, assessment in parsed.items():
            checked, problems = _check_content(assessment, by_key[key])
            if problems:
                complaints.setdefault(key, []).extend(problems)
            else:
                settled[key] = checked

        if not complaints:
            return settled, {}

        if content_left == 0:
            return settled, {key: [c.detail for c in items] for key, items in sorted(complaints.items())}
        content_left -= 1

        pending = [by_key[key] for key in sorted(complaints)]
        note = _retry_note(complaints)

    raise AssertionError(
        f"still going after {max_calls} calls. Every round must return, raise or spend one retry; "
        f"getting here means some path forgot to spend its retry"
    )


def analyze(
    clusters: Sequence[CompanyCluster],
    *,
    facts: dict[str, Any],
    config: ScoringConfig,
    client: Any,
    now: datetime | None = None,
) -> tuple[dict[str, Assessment], dict[str, list[str]]]:
    """Score a list of companies on all seven dimensions. Entry point of this module; batching happens
    here.
    """
    now = now or datetime.now(UTC)

    out: dict[str, Assessment] = {}
    discarded: dict[str, list[str]] = {}

    unusable = 0

    for start in range(0, len(clusters), config.batch_size):
        batch = clusters[start : start + config.batch_size]

        try:
            llm_by_key, bad = assess_batch(batch, facts=facts, config=config, client=client)
        except LlmOutputUnusable as err:
            unusable += 1
            if unusable > config.max_unusable_batches:
                raise
            print(
                f"[analyzer] output of this batch is unusable, dropping it and moving on (batch {unusable} "
                f"this run): {err}"
            )
            llm_by_key = {}
            bad = {company_key(c): [f"the model gave no usable answer: {err.reason}"] for c in batch}

        wanted = {company_key(c) for c in batch}
        assert set(llm_by_key) | set(bad) == wanted and not set(llm_by_key) & set(bad), (
            f"batch {sorted(wanted)} does not match assessed {sorted(llm_by_key)} plus discarded "
            f"{sorted(bad)}"
        )
        discarded.update(bad)

        for cluster in batch:
            key = company_key(cluster)

            if key not in llm_by_key:
                continue

            llm = llm_by_key[key]
            det = deterministic_scores(cluster, config=config, now=now)
            out[key] = Assessment(llm=llm, det=det, score=weighted_score(llm, det, config))

    return out, discarded
