from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from discovery.analyzer import load_facts, load_scoring
from discovery.cooldown import load_cooldown_config
from discovery.pipeline import run_discovery
from discovery.prefilter import load_rules
from models import (
    ActorType,
    CompanyRef,
    ExecutionStatus,
    LeadState,
    LeadStatus,
    QueryPool,
    QuerySpec,
    RawSignal,
    RunStatus,
    SavedLead,
    SourceType,
    TriageVerdict,
)

NOW = datetime(2026, 9, 1, 14, 0, tzinfo=UTC)

QUOTE = "we need a manufacturing partner"


class FakeStore:
    def __init__(
        self,
        *,
        prior_seen: frozenset[str] = frozenset(),
        states: dict[int, LeadState] | None = None,
        identity_index: dict[tuple[str, str], int] | None = None,
        explode_in: set[str] | None = None,
    ) -> None:
        self.run_id = 77
        self.prior_seen = prior_seen
        self.states_by_lead = dict(states or {})
        self.identity_index = dict(identity_index or {})
        self.explode_in = set(explode_in or ())

        self.seen_days: int | None = None
        self.signals: dict[str, int] = {}
        self.evidence: list[tuple[int, str]] = []
        self.assessments: list[SimpleNamespace] = []
        self.hits: list = []
        self.marked: list[int] = []
        self.executions: list[dict] = []
        self.committed: bool | None = None

        self._next_signal_id = 300
        self._next_lead_id = 500

    def _explode(self, name: str) -> None:
        if name in self.explode_in:
            raise RuntimeError(f"{name} is down")

    def seen_content_hashes(self, *, days: int) -> frozenset[str]:
        self.seen_days = days
        return self.prior_seen

    def start_execution(self, *, query_id: int) -> int:
        self._explode("start_execution")
        execution_id = 140 + len(self.executions)
        self.executions.append({"id": execution_id, "query_id": query_id, "status": ExecutionStatus.RUNNING})
        return execution_id

    def finish_execution(self, execution_id, *, status, counters, error=None) -> None:
        self._explode("finish_execution")
        counters.check_always()
        if status is ExecutionStatus.COMPLETED:
            counters.check()
        row = next(r for r in self.executions if r["id"] == execution_id)
        row.update(status=status, counters=counters, error=error)

    def insert_signals(self, signals) -> dict[str, int]:
        self._explode("insert_signals")
        out: dict[str, int] = {}
        for signal in signals:
            if signal.external_id not in self.signals:
                self.signals[signal.external_id] = self._next_signal_id
                self._next_signal_id += 1
            out[signal.external_id] = self.signals[signal.external_id]
        return out

    def save_clusters(self, clusters, *, signal_ids) -> tuple[SavedLead, ...]:
        self._explode("save_clusters")
        saved: list[SavedLead] = []
        for cluster in clusters:
            key = cluster.ref.identity_key
            novel = key not in self.identity_index
            if novel:
                self.identity_index[key] = self._next_lead_id
                self._next_lead_id += 1
            lead_id = self.identity_index[key]

            rows = 0
            for candidate in cluster.candidates:
                pair = (lead_id, candidate.signal.content_hash)
                if pair not in self.evidence:
                    self.evidence.append(pair)
                    rows += 1
            saved.append(SavedLead(lead_id=lead_id, novel=novel, evidence_rows=rows))
        return tuple(saved)

    def lead_states(self, lead_ids) -> dict[int, LeadState]:
        self._explode("lead_states")
        default = LeadState(TriageVerdict.RESEARCHABLE, None, 0)
        return {lead_id: self.states_by_lead.get(lead_id, default) for lead_id in lead_ids}

    def save_assessment(self, lead_id, *, assessment, status, cooldown_until, strikes, analyzed_at) -> None:
        self.assessments.append(
            SimpleNamespace(
                lead_id=lead_id,
                score=assessment.score,
                status=status,
                cooldown_until=cooldown_until,
                strikes=strikes,
            )
        )

    def record_discovery_hits(self, hits) -> None:
        self.hits.extend(hits)

    def mark_ran(self, query_id, *, ran_at) -> None:
        self.marked.append(query_id)

    def finish(self, *, commit: bool) -> None:
        assert self.committed is None, "finish runs once per run and was called a second time"
        self.committed = commit

    def execution(self, query_id: int) -> dict:
        return next(r for r in self.executions if r["query_id"] == query_id)

    def counters(self, query_id: int):
        return self.execution(query_id)["counters"]


class FakeAdapter:
    name = "fake"

    def __init__(self, plan: dict[int, list[RawSignal] | Exception]) -> None:
        self._plan = plan
        self._billed = 0

    def fetch(self, spec: QuerySpec, *, max_items: int) -> list[RawSignal]:
        planned = self._plan[spec.query_id]
        if isinstance(planned, Exception):
            raise planned
        self._billed = len(planned)
        return list(planned)

    def billed_items(self) -> int:
        return self._billed


class EchoClient:
    def __init__(self, *, dims: dict[str, dict] | None = None, explode: bool = False) -> None:
        self._dims = dims or {}
        self._explode = explode
        self.asked: list[list[str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if self._explode:
            raise RuntimeError("rate limited")
        user = kwargs["messages"][1]["content"]
        keys = re.findall(r'"company_key": "([^"]+)"', user)
        self.asked.append(keys)
        rows = []
        for key in keys:
            row = {
                "company_key": key,
                "icp_fit": 8,
                "signal_strength": 7,
                "seniority": 6,
                "moq_fit": 7,
                "analysis": "looks like a real buyer",
                "evidence_means": "the quoted line is this company saying it",
                "evidence_quotes": [QUOTE],
            }
            row.update(self._dims.get(key, {}))
            rows.append(row)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps({"assessments": rows}), refusal=None),
                )
            ]
        )


def spec(query_id: int, text: str = "Kickstarter AND (collar OR sensor)") -> QuerySpec:
    return QuerySpec(
        query_id=query_id,
        text=text,
        source_type=SourceType.LINKEDIN_POST,
        pool=QueryPool.CANDIDATE,
        cadence_days=1,
        filters={},
    )


def post(
    external_id: str,
    *,
    mentions: tuple[CompanyRef, ...],
    query: str = "Kickstarter AND (collar OR sensor)",
    text: str | None = None,
) -> RawSignal:
    return RawSignal(
        source="fake",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url=f"https://www.linkedin.com/posts/{external_id}",
        text=text or f"Update from {external_id}: our campaign wrapped and {QUOTE}.",
        query_search=query,
        actor_name="Someone",
        actor_headline="Founder",
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=mentions,
        reposted_from=None,
        observed_at=datetime(2026, 8, 30, tzinfo=UTC),
        raw={},
    )


LUMORA = CompanyRef("Lumora", "111", None, None)
VENTURO = CompanyRef("Venturo", "222", None, None)


def run(queries, adapter, store, *, client=None, **overrides):
    kwargs = dict(
        adapter=adapter,
        store=store,
        llm_client=client if client is not None else EchoClient(),
        rules=load_rules(),
        facts=load_facts(),
        scoring=load_scoring(),
        cooldown=load_cooldown_config(),
        max_posts_per_query=40,
        seen_days=10,
        now=NOW,
    )
    kwargs.update(overrides)
    return run_discovery(queries, **kwargs)


def test_two_queries_finding_one_company_each_get_the_credit():
    store = FakeStore()
    adapter = FakeAdapter({30: [post("p-1", mentions=(LUMORA,))], 31: [post("p-2", mentions=(LUMORA,))]})

    result = run([spec(30), spec(31)], adapter, store)

    assert result.status is RunStatus.COMPLETED
    assert result.company_count == 1
    assert len(store.assessments) == 1
    assert len(store.evidence) == 2

    for query_id in (30, 31):
        counters = store.counters(query_id)
        assert counters.unique_company_count == 1
        assert counters.researchable_lead_count == 1
        assert counters.novel_lead_count == 1
        assert counters.qualified_lead_count == 1

    assert [(hit.query_id, hit.novel) for hit in store.hits] == [(30, True), (31, True)]
    assert store.marked == [30, 31]
    assert store.committed is True


def test_a_second_query_hitting_the_same_post_is_attributed_to_this_run():
    same = post("p-1", mentions=(LUMORA,))
    store = FakeStore()
    result = run([spec(30), spec(31)], FakeAdapter({30: [same], 31: [same]}), store)

    assert result.status is RunStatus.COMPLETED
    assert store.counters(30).drop_reasons == {}
    assert store.counters(31).drop_reasons == {"seen_hash_in_run": 1}
    assert store.counters(31).unique_company_count == 0


def test_a_hash_seen_in_an_earlier_run_is_attributed_to_that_run():
    only = post("p-1", mentions=(LUMORA,))
    from discovery.normalize import to_signal

    store = FakeStore(prior_seen=frozenset({to_signal(only).content_hash}))
    result = run([spec(30)], FakeAdapter({30: [only]}), store)

    assert store.seen_days == 10
    assert store.counters(30).drop_reasons == {"seen_hash_prior_run": 1}
    assert result.company_count == 0


def test_a_company_already_in_the_database_is_not_novel():
    store = FakeStore(identity_index={("li_id", "111"): 501})
    result = run([spec(30)], FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}), store)

    assert result.lead_ids == {"li_id:111": 501}
    assert store.counters(30).unique_company_count == 1
    assert store.counters(30).novel_lead_count == 0
    assert [hit.novel for hit in store.hits] == [False]


def test_a_low_score_is_analyzed_but_does_not_count_as_qualified():
    store = FakeStore()
    client = EchoClient(
        dims={"li_id:111": {"icp_fit": 6, "signal_strength": 1, "seniority": 0, "moq_fit": 2}}
    )
    run([spec(30)], FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}), store, client=client)

    counters = store.counters(30)
    assert counters.researchable_lead_count == 1
    assert counters.qualified_lead_count == 0
    assert store.assessments[0].score < load_cooldown_config().qualified_score
    assert store.assessments[0].status is LeadStatus.NEW
    assert store.assessments[0].cooldown_until == NOW + timedelta(days=14)


def test_a_cooling_company_is_counted_but_not_analyzed():
    store = FakeStore(
        identity_index={("li_id", "111"): 501},
        states={501: LeadState(TriageVerdict.COOLING, 44, 1)},
    )
    run([spec(30)], FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}), store)

    counters = store.counters(30)
    assert (counters.unique_company_count, counters.cooldown_skipped_count) == (1, 0 + 1)
    assert counters.researchable_lead_count == 0
    assert store.assessments == []


def test_skip_cooldown_lets_a_terminal_company_through():
    store = FakeStore(
        identity_index={("li_id", "111"): 501},
        states={501: LeadState(TriageVerdict.EXCLUDED, 12, 3)},
    )
    run(
        [spec(30)],
        FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}),
        store,
        skip_cooldown=True,
    )

    assert store.counters(30).researchable_lead_count == 1
    assert store.counters(30).excluded_skipped_count == 0
    assert store.assessments[0].status is LeadStatus.NEW


def test_two_identity_channels_landing_on_one_row_are_analyzed_once():
    strong = CompanyRef("Lumora Technology", "111", None, None)
    weak = CompanyRef("Lumora", None, None, None)
    store = FakeStore(
        identity_index={("li_id", "111"): 505, ("name", "lumora"): 505},
    )
    result = run(
        [spec(30)],
        FakeAdapter({30: [post("p-1", mentions=(strong,)), post("p-2", mentions=(weak,))]}),
        store,
    )

    assert len(store.assessments) == 1
    assert result.warnings and "landed on the same row" in result.warnings[0]
    assert len(result.lead_ids) == 2
    assert result.company_count == 1


def test_one_failed_query_does_not_stop_the_run():
    store = FakeStore()
    adapter = FakeAdapter({30: RuntimeError("Apify run failed: 502"), 31: [post("p-2", mentions=(VENTURO,))]})

    result = run([spec(30), spec(31)], adapter, store)

    assert result.status is RunStatus.PARTIAL
    assert [(o.query_id, o.status) for o in result.per_query] == [
        (30, ExecutionStatus.FAILED),
        (31, ExecutionStatus.COMPLETED),
    ]
    assert result.per_query[0].error == "RuntimeError: Apify run failed: 502"
    assert store.marked == [31]
    assert store.execution(30)["status"] is ExecutionStatus.FAILED
    assert set(store.signals) == {"p-2"}
    assert store.committed is True


def test_per_query_order_follows_the_input_not_the_outcome():
    store = FakeStore()
    adapter = FakeAdapter(
        {
            30: [post("p-1", mentions=(LUMORA,))],
            31: TimeoutError("read timeout"),
            29: [post("p-3", mentions=(VENTURO,))],
        }
    )
    result = run([spec(30), spec(31), spec(29)], adapter, store)

    assert [o.query_id for o in result.per_query] == [30, 31, 29]
    assert result.status is RunStatus.PARTIAL


def test_no_query_succeeded_still_commits_the_failure_records():
    store = FakeStore()
    result = run([spec(30)], FakeAdapter({30: RuntimeError("Apify run failed: 502")}), store)

    assert result.status is RunStatus.FAILED
    assert result.company_count == 0
    assert store.committed is True
    assert store.marked == []
    assert store.hits == []
    assert result.warnings == ("query 30 harvest failed: RuntimeError: Apify run failed: 502",)


def test_a_stage_two_failure_rolls_back_the_whole_run():
    store = FakeStore(explode_in={"save_clusters"})
    with pytest.raises(RuntimeError, match="save_clusters"):
        run([spec(30)], FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}), store)

    assert store.committed is False
    assert store.assessments == []


def test_a_model_that_keeps_failing_rolls_back_too():
    store = FakeStore()
    with pytest.raises(RuntimeError):
        run(
            [spec(30)],
            FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}),
            store,
            client=EchoClient(explode=True),
        )

    assert store.committed is False
    assert store.assessments == []


def test_a_dead_transaction_still_rolls_back():
    store = FakeStore(explode_in={"insert_signals", "finish_execution"})
    with pytest.raises(RuntimeError):
        run([spec(30)], FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}), store)

    assert store.committed is False


def test_persist_false_walks_the_same_path_then_throws_it_away():
    store = FakeStore()
    result = run(
        [spec(30)],
        FakeAdapter({30: [post("p-1", mentions=(LUMORA,))]}),
        store,
        persist=False,
    )

    assert result.status is RunStatus.COMPLETED
    assert len(store.assessments) == 1
    assert len(store.hits) == 1
    assert store.execution(30)["status"] is ExecutionStatus.COMPLETED
    assert store.committed is False


def test_counters_reconcile_across_the_funnel():
    store = FakeStore()
    posts = [
        post("p-1", mentions=(LUMORA,)),
        post("p-2", mentions=(), text="Great deal on furniture hardware and cabinet doors."),
        post("p-3", mentions=(), text="Nothing relevant here at all."),
    ]
    run([spec(30)], FakeAdapter({30: posts}), store)

    counters = store.counters(30)
    assert counters.raw_result_count == 3
    assert counters.signal_dropped_count == 2
    assert sum(counters.drop_reasons.values()) == (
        counters.signal_dropped_count + counters.candidate_dropped_count
    )
    assert (
        counters.researchable_lead_count + counters.cooldown_skipped_count + counters.excluded_skipped_count
        == counters.unique_company_count
        == 1
    )
