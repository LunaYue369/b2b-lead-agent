"""The shared discovery core as one function, called by both entry points."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from adapters.base import SourceAdapter
from discovery.analyzer import ScoringConfig, analyze, company_key
from discovery.cooldown import CooldownConfig, next_cooldown
from discovery.normalize import to_candidates, to_clusters, to_signal
from discovery.prefilter import FilterRules, drop_candidates, drop_signals
from models import (
    Assessment,
    Candidate,
    CompanyCluster,
    DiscoveryHit,
    DiscoveryResult,
    ExecutionCounters,
    ExecutionStatus,
    LeadState,
    LeadType,
    QueryOutcome,
    QuerySpec,
    RunStatus,
    SavedLead,
    Signal,
    TriageVerdict,
)
from persistence.base import DiscoveryStore


@dataclass(frozen=True)
class _QueryHarvest:
    kept_signals: tuple[Signal, ...]
    candidates: tuple[Candidate, ...]
    signal_ids: dict[str, int]
    counters: ExecutionCounters


@dataclass
class _QueryRun:
    spec: QuerySpec
    execution_id: int
    counters: ExecutionCounters
    harvest: _QueryHarvest | None = None
    error: str | None = None

    def outcome(self) -> QueryOutcome:
        return QueryOutcome(
            query_id=self.spec.query_id,
            execution_id=self.execution_id,
            status=ExecutionStatus.FAILED if self.harvest is None else ExecutionStatus.COMPLETED,
            counters=self.counters,
            error=self.error,
        )


def _collect_one_query(
    spec: QuerySpec,
    *,
    adapter: SourceAdapter,
    store: DiscoveryStore,
    rules: FilterRules,
    prior_seen: frozenset[str],
    run_seen: frozenset[str],
    max_posts_per_query: int,
    counters: ExecutionCounters,
) -> _QueryHarvest:
    raw_signals = adapter.fetch(spec, max_items=max_posts_per_query)
    counters.raw_result_count = len(raw_signals)
    counters.billed_item_count = adapter.billed_items()

    signals = [to_signal(raw) for raw in raw_signals]
    kept_signals, signal_drops = drop_signals(
        signals, rules=rules, seen_content_hashes=prior_seen, run_seen=run_seen
    )
    counters.signal_dropped_count = len(signal_drops)
    for drop in signal_drops:
        counters.bump_drop(drop.reason)

    candidates = [candidate for signal in kept_signals for candidate in to_candidates(signal)]
    kept_candidates, candidate_drops = drop_candidates(candidates, rules=rules)
    counters.candidate_dropped_count = len(candidate_drops)
    for drop in candidate_drops:
        counters.bump_drop(drop.reason)

    signal_ids = store.insert_signals(kept_signals)

    return _QueryHarvest(
        kept_signals=tuple(kept_signals),
        candidates=tuple(kept_candidates),
        signal_ids=signal_ids,
        counters=counters,
    )


@dataclass(frozen=True)
class _RunAnalysis:
    clusters: tuple[CompanyCluster, ...]
    saved: tuple[SavedLead, ...]
    states: dict[int, LeadState]
    lead_ids: dict[str, int]
    scored: dict[str, Assessment]
    discarded: dict[str, list[str]]
    merged_away: tuple[str, ...]


def _merge_and_analyze(
    harvests: Sequence[_QueryHarvest],
    *,
    store: DiscoveryStore,
    llm_client: Any,
    facts: dict[str, Any],
    scoring: ScoringConfig,
    cooldown: CooldownConfig,
    now: datetime,
    skip_cooldown: bool,
) -> _RunAnalysis:
    candidates = [candidate for harvest in harvests for candidate in harvest.candidates]
    signal_ids = {
        external_id: signal_id
        for harvest in harvests
        for external_id, signal_id in harvest.signal_ids.items()
    }

    clusters = to_clusters(candidates)
    saved = store.save_clusters(clusters, signal_ids=signal_ids)

    lead_ids = {company_key(cluster): entry.lead_id for cluster, entry in zip(clusters, saved, strict=True)}
    if len(lead_ids) != len(clusters):
        raise ValueError(
            f"company_key collision: {len(clusters)} clusters produced only {len(lead_ids)} keys"
        )

    states = store.lead_states([entry.lead_id for entry in saved])
    if skip_cooldown:
        states = {
            lead_id: replace(state, verdict=TriageVerdict.RESEARCHABLE) for lead_id, state in states.items()
        }

    researchable: list[tuple[CompanyCluster, SavedLead]] = []
    merged_away: list[str] = []
    taken: set[int] = set()
    for cluster, entry in zip(clusters, saved, strict=True):
        if states[entry.lead_id].verdict is not TriageVerdict.RESEARCHABLE:
            continue
        if entry.lead_id in taken:
            merged_away.append(company_key(cluster))
            continue
        taken.add(entry.lead_id)
        researchable.append((cluster, entry))

    if not researchable:
        return _RunAnalysis(
            clusters=clusters,
            saved=saved,
            states=states,
            lead_ids=lead_ids,
            scored={},
            discarded={},
            merged_away=tuple(merged_away),
        )

    scored, discarded = analyze(
        [cluster for cluster, _ in researchable],
        facts=facts,
        config=scoring,
        client=llm_client,
        now=now,
    )

    for cluster, entry in researchable:
        assessment = scored.get(company_key(cluster))
        if assessment is None:
            continue
        state = states[entry.lead_id]
        decision = next_cooldown(
            assessment,
            previous_score=state.previous_score,
            strikes=state.cooldown_strikes,
            config=cooldown,
            now=now,
        )
        store.save_assessment(
            entry.lead_id,
            assessment=assessment,
            status=decision.status,
            cooldown_until=decision.cooldown_until,
            strikes=decision.strikes,
            analyzed_at=now,
        )

    return _RunAnalysis(
        clusters=clusters,
        saved=saved,
        states=states,
        lead_ids=lead_ids,
        scored=scored,
        discarded=discarded,
        merged_away=tuple(merged_away),
    )


def _candidate_key(candidate: Candidate) -> tuple[str, LeadType, tuple[str, str]]:
    return (candidate.signal.external_id, candidate.lead_type, candidate.company.identity_key)


def _attribute(
    pairs: Sequence[tuple[QuerySpec, _QueryHarvest]],
    analysis: _RunAnalysis,
    *,
    qualified_score: int,
) -> tuple[DiscoveryHit, ...]:
    lead_of: dict[tuple[str, LeadType, tuple[str, str]], int] = {}
    novel_by_lead: dict[int, bool] = {}
    qualified: set[int] = set()
    for cluster, entry in zip(analysis.clusters, analysis.saved, strict=True):
        for candidate in cluster.candidates:
            lead_of[_candidate_key(candidate)] = entry.lead_id
        novel_by_lead[entry.lead_id] = novel_by_lead.get(entry.lead_id, False) or entry.novel
        assessment = analysis.scored.get(company_key(cluster))
        if assessment is not None and assessment.score >= qualified_score:
            qualified.add(entry.lead_id)

    hits: list[DiscoveryHit] = []
    for spec, harvest in pairs:
        hit_leads = sorted({lead_of[_candidate_key(c)] for c in harvest.candidates})

        tally = Counter(analysis.states[lead_id].verdict for lead_id in hit_leads)
        counters = harvest.counters
        counters.unique_company_count = len(hit_leads)
        counters.researchable_lead_count = tally[TriageVerdict.RESEARCHABLE]
        counters.cooldown_skipped_count = tally[TriageVerdict.COOLING]
        counters.excluded_skipped_count = tally[TriageVerdict.EXCLUDED]
        counters.novel_lead_count = sum(1 for lead_id in hit_leads if novel_by_lead[lead_id])
        counters.qualified_lead_count = sum(1 for lead_id in hit_leads if lead_id in qualified)
        counters.check()

        hits += [
            DiscoveryHit(query_id=spec.query_id, lead_id=lead_id, novel=novel_by_lead[lead_id])
            for lead_id in hit_leads
        ]

    return tuple(hits)


def run_discovery(
    queries: Sequence[QuerySpec],
    *,
    adapter: SourceAdapter,
    store: DiscoveryStore,
    llm_client: Any,
    rules: FilterRules,
    facts: dict[str, Any],
    scoring: ScoringConfig,
    cooldown: CooldownConfig,
    max_posts_per_query: int,
    seen_days: int,
    now: datetime,
    skip_cooldown: bool = False,
    persist: bool = True,
) -> DiscoveryResult:
    """Run one round: harvest, filter, cluster, analyse, persist. Returns plain data."""
    finished = False
    try:
        prior_seen = store.seen_content_hashes(days=seen_days)
        run_seen: set[str] = set()

        runs: list[_QueryRun] = []

        for spec in queries:
            counters = ExecutionCounters()
            execution_id = store.start_execution(query_id=spec.query_id)
            try:
                harvest = _collect_one_query(
                    spec,
                    adapter=adapter,
                    store=store,
                    rules=rules,
                    prior_seen=prior_seen,
                    run_seen=frozenset(run_seen),
                    max_posts_per_query=max_posts_per_query,
                    counters=counters,
                )
            except Exception as err:
                reason = f"{type(err).__name__}: {err}"
                store.finish_execution(
                    execution_id,
                    status=ExecutionStatus.FAILED,
                    counters=counters,
                    error=reason,
                )
                runs.append(
                    _QueryRun(
                        spec=spec,
                        execution_id=execution_id,
                        counters=counters,
                        error=reason,
                    )
                )
                continue

            run_seen |= {signal.content_hash for signal in harvest.kept_signals}
            runs.append(_QueryRun(spec=spec, execution_id=execution_id, counters=counters, harvest=harvest))

        ok = [run for run in runs if run.harvest is not None]
        warnings = [
            f"query {run.spec.query_id} harvest failed: {run.error}" for run in runs if run.harvest is None
        ]

        if not ok:
            finished = True
            store.finish(commit=persist)
            return DiscoveryResult(
                run_id=store.run_id,
                status=RunStatus.FAILED,
                per_query=tuple(run.outcome() for run in runs),
                scored={},
                lead_ids={},
                discarded={},
                warnings=tuple(warnings),
            )

        analysis = _merge_and_analyze(
            [run.harvest for run in ok],
            store=store,
            llm_client=llm_client,
            facts=facts,
            scoring=scoring,
            cooldown=cooldown,
            now=now,
            skip_cooldown=skip_cooldown,
        )
        hits = _attribute(
            [(run.spec, run.harvest) for run in ok],
            analysis,
            qualified_score=cooldown.qualified_score,
        )
        store.record_discovery_hits(hits)

        for run in ok:
            store.finish_execution(run.execution_id, status=ExecutionStatus.COMPLETED, counters=run.counters)
            store.mark_ran(run.spec.query_id, ran_at=now)

        if analysis.merged_away:
            warnings.append(
                "two identity channels of these companies landed on the same row and were analysed once: "
                + ", ".join(analysis.merged_away)
            )

        finished = True
        store.finish(commit=persist)
        return DiscoveryResult(
            run_id=store.run_id,
            status=RunStatus.COMPLETED if len(ok) == len(runs) else RunStatus.PARTIAL,
            per_query=tuple(run.outcome() for run in runs),
            scored=analysis.scored,
            lead_ids=analysis.lead_ids,
            discarded=analysis.discarded,
            warnings=tuple(warnings),
        )
    except Exception:
        if not finished:
            store.finish(commit=False)
        raise
