from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from discovery.analyzer import (
    RESPONSE_SCHEMA,
    BatchIdentityMismatch,
    Complaint,
    LlmCallFailed,
    LlmOutputUnusable,
    LlmRequestFailed,
    ScoringConfig,
    _brief,
    _check_content,
    _identity_note,
    _retry_note,
    _table_lookup,
    analyze,
    assess_batch,
    build_messages,
    company_key,
    deterministic_scores,
    load_facts,
    load_scoring,
    parse_assessments,
    weighted_score,
)
from models import (
    ActorType,
    AssessmentProblem,
    Candidate,
    CompanyCluster,
    CompanyRef,
    LeadType,
    LlmAssessment,
    RawSignal,
    RepostedFrom,
    Signal,
    SourceType,
)

NOW = datetime(2026, 8, 28, tzinfo=UTC)


def _signal(text: str, *, external_id: str, days_ago: int) -> Signal:
    raw = RawSignal(
        source="harvestapi_posts",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url="https://www.linkedin.com/posts/x",
        text=text,
        query_search="Kickstarter AND sensor",
        actor_name="Someone",
        actor_headline="Founder",
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=(),
        reposted_from=None,
        observed_at=NOW - timedelta(days=days_ago),
        raw={},
    )
    return Signal.from_raw(
        raw,
        content_hash=f"H-{external_id}",
        matched_terms=("sensor",),
        fact_hash=f"F-{external_id}",
    )


def _repost_signal(*, outer: str, inner: str, external_id: str, days_ago: int) -> Signal:
    raw = RawSignal(
        source="harvestapi_posts",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url="https://www.linkedin.com/posts/x",
        text=outer,
        query_search="Kickstarter AND sensor",
        actor_name="Someone",
        actor_headline="Founder",
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=(),
        reposted_from=RepostedFrom(
            external_id=f"{external_id}-orig",
            url="https://www.linkedin.com/posts/orig",
            text=inner,
            actor_name="Jane Doe",
            actor_headline="Founder at Tagwise",
            actor_url="https://www.linkedin.com/in/jane/",
            actor_type=ActorType.PROFILE,
            actor_company=None,
            mentioned_companies=(),
            observed_at=NOW - timedelta(days=days_ago + 1),
        ),
        observed_at=NOW - timedelta(days=days_ago),
        raw={},
    )
    return Signal.from_raw(
        raw,
        content_hash=f"H-{external_id}",
        matched_terms=("sensor",),
        fact_hash=f"F-{external_id}",
    )


class _ScriptedClient:
    def __init__(self, rounds: list[list[dict]], *, finish_reason: str = "stop") -> None:
        self._rounds = list(rounds)
        self._finish_reason = finish_reason
        self.users: list[str] = []
        self.kwargs: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs) -> SimpleNamespace:
        self.users.append(kwargs["messages"][1]["content"])
        self.kwargs.append(kwargs)
        rows = self._rounds.pop(0)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self._finish_reason,
                    message=SimpleNamespace(content=json.dumps({"assessments": rows}), refusal=None),
                )
            ]
        )


def _cluster(ref: CompanyRef, *signals: Signal) -> CompanyCluster:
    return CompanyCluster(
        ref=ref,
        candidates=[Candidate(company=ref, lead_type=LeadType.MENTIONED, signal=s) for s in signals],
    )


def _llm(**kw) -> LlmAssessment:
    base = dict(
        icp_fit=10,
        signal_strength=10,
        seniority=10,
        moq_fit=10,
        analysis="",
        evidence_quotes=(),
    )
    base.update(kw)
    return LlmAssessment(**base)


def test_table_lookup_takes_the_first_matching_band():
    days = ((3, 10), (7, 8), (30, 4))
    assert _table_lookup(days, 1, ascending=True) == 10
    assert _table_lookup(days, 5, ascending=True) == 8
    assert _table_lookup(days, 30, ascending=True) == 4

    counts = ((4, 10), (2, 6), (1, 3))
    assert _table_lookup(counts, 9, ascending=False) == 10
    assert _table_lookup(counts, 2, ascending=False) == 6
    assert _table_lookup(counts, 1, ascending=False) == 3


def test_table_lookup_blows_up_instead_of_returning_zero():
    with pytest.raises(ValueError, match="does not cover"):
        _table_lookup(((3, 10), (7, 8)), 99, ascending=True)


def test_deterministic_scores_reward_fresh_reachable_corroborated():
    config = load_scoring()
    ref = CompanyRef("Lumora", "106000010", "https://www.linkedin.com/company/lumora/", "lumora.com")
    cluster = _cluster(
        ref,
        _signal("event one", external_id="a", days_ago=1),
        _signal("event two", external_id="b", days_ago=9),
    )

    det = deterministic_scores(cluster, config=config, now=NOW)

    assert det.recency == 10
    assert det.reachability == config.reachability["has_domain"]
    assert det.corroboration == 6


def test_deterministic_scores_punish_weak_identity_and_old_events():
    config = load_scoring()
    cluster = _cluster(
        CompanyRef("Some Tracker Factory", None, None, None),
        _signal("old event", external_id="c", days_ago=60),
    )

    det = deterministic_scores(cluster, config=config, now=NOW)

    assert det.recency == 2
    assert det.reachability == config.reachability["name_only"]
    assert det.corroboration == 3


def test_recency_uses_the_newest_event_not_the_average():
    config = load_scoring()
    ref = CompanyRef("Lumora", "1", None, None)
    old_only = _cluster(ref, _signal("old", external_id="a", days_ago=60))
    old_and_new = _cluster(
        ref,
        _signal("old", external_id="a", days_ago=60),
        _signal("new", external_id="b", days_ago=1),
    )

    assert deterministic_scores(old_only, config=config, now=NOW).recency == 2
    assert deterministic_scores(old_and_new, config=config, now=NOW).recency == 10


def test_a_future_timestamp_does_not_sneak_past_the_table():
    config = load_scoring()
    cluster = _cluster(CompanyRef("Lumora", "1", None, None), _signal("odd", external_id="a", days_ago=-5))
    assert deterministic_scores(cluster, config=config, now=NOW).recency == 10


def test_full_marks_is_exactly_one_hundred():
    config = load_scoring()
    det = deterministic_scores(
        _cluster(
            CompanyRef("Lumora", "1", "https://www.linkedin.com/company/lumora/", "lumora.com"),
            _signal("one", external_id="a", days_ago=0),
            _signal("two", external_id="b", days_ago=0),
            _signal("three", external_id="c", days_ago=0),
            _signal("four", external_id="d", days_ago=0),
        ),
        config=config,
        now=NOW,
    )
    assert weighted_score(_llm(), det, config) == 100


def test_a_category_mismatch_cannot_be_rescued_by_the_deterministic_half():
    config = load_scoring()
    det = deterministic_scores(
        _cluster(
            CompanyRef("Google", "1", "https://www.linkedin.com/company/google/", "google.com"),
            *[_signal(f"item {i}", external_id=str(i), days_ago=0) for i in range(4)],
        ),
        config=config,
        now=NOW,
    )
    nothing = _llm(icp_fit=0, signal_strength=0, seniority=0, moq_fit=0)
    assert weighted_score(nothing, det, config) == 30


def test_a_category_mismatch_is_capped_even_when_every_other_dimension_is_strong():
    config = load_scoring()
    det = deterministic_scores(
        _cluster(
            CompanyRef("QBX", "1", "https://www.linkedin.com/company/qbx/", None),
            *[_signal(f"item {i}", external_id=str(i), days_ago=10) for i in range(3)],
        ),
        config=config,
        now=NOW,
    )
    strong_elsewhere = _llm(icp_fit=0, signal_strength=8, seniority=8, moq_fit=8)

    assert weighted_score(strong_elsewhere, det, config) == config.off_category_cap


def test_the_cap_stays_below_the_annotation_band():
    from triggers.harvest import load_run_config

    assert load_scoring().off_category_cap < load_run_config().review_score


def test_weights_that_do_not_add_to_a_hundred_blow_up():
    config = load_scoring()
    broken = ScoringConfig(**{**config.__dict__, "llm_weights": {**config.llm_weights, "icp_fit": 24}})
    with pytest.raises(ValueError, match="weights add up to"):
        weighted_score(
            _llm(),
            deterministic_scores(
                _cluster(CompanyRef("A", "1", None, None), _signal("x", external_id="a", days_ago=0)),
                config=config,
                now=NOW,
            ),
            broken,
        )


def _row(key: str, **kw) -> dict:
    base = dict(
        company_key=key,
        icp_fit=5,
        signal_strength=5,
        seniority=5,
        moq_fit=5,
        analysis="ok",
        evidence_means="ok",
        evidence_quotes=[],
    )
    base.update(kw)
    return base


def test_parse_maps_answers_back_by_key_not_by_position():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))
    b = _cluster(CompanyRef("Venturo", "222", None, None), _signal("y", external_id="b", days_ago=0))
    payload = {"assessments": [_row(company_key(b), icp_fit=9), _row(company_key(a), icp_fit=2)]}

    out, complaints = parse_assessments(payload, [a, b])

    assert out[company_key(a)].icp_fit == 2
    assert out[company_key(b)].icp_fit == 9
    assert complaints == {}


def test_a_missing_company_blows_up_instead_of_disappearing():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))
    b = _cluster(CompanyRef("Venturo", "222", None, None), _signal("y", external_id="b", days_ago=0))
    with pytest.raises(BatchIdentityMismatch) as err:
        parse_assessments({"assessments": [_row(company_key(a))]}, [a, b])

    assert err.value.missing == [company_key(b)]
    assert err.value.extra == []


def test_an_invented_company_blows_up():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))
    payload = {"assessments": [_row(company_key(a)), _row("li_id:999999")]}
    with pytest.raises(BatchIdentityMismatch) as err:
        parse_assessments(payload, [a])

    assert err.value.extra == ["li_id:999999"]


def test_a_score_out_of_range_is_caught_here_not_at_the_database():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))
    b = _cluster(CompanyRef("Venturo", "222", None, None), _signal("y", external_id="b", days_ago=0))
    payload = {"assessments": [_row(company_key(a), icp_fit=11, seniority=-1), _row(company_key(b))]}

    out, complaints = parse_assessments(payload, [a, b])

    assert list(out) == [company_key(b)]
    assert [c.detail for c in complaints[company_key(a)]] == ["icp_fit=11", "seniority=-1"]
    assert {c.kind for c in complaints[company_key(a)]} == {AssessmentProblem.SCORE_OUT_OF_RANGE}


def test_the_same_company_answered_twice_blows_up():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))
    b = _cluster(CompanyRef("Venturo", "222", None, None), _signal("y", external_id="b", days_ago=0))
    payload = {
        "assessments": [
            _row(company_key(a), icp_fit=9),
            _row(company_key(a), icp_fit=1),
            _row(company_key(b)),
        ]
    }

    with pytest.raises(BatchIdentityMismatch) as err:
        parse_assessments(payload, [a, b])

    assert err.value.duplicated == [company_key(a)]
    assert err.value.missing == [] and err.value.extra == []


def test_an_empty_analysis_is_not_accepted():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))

    out, complaints = parse_assessments({"assessments": [_row(company_key(a), analysis="  ")]}, [a])

    assert out == {}
    assert [c.kind for c in complaints[company_key(a)]] == [AssessmentProblem.EMPTY_ANALYSIS]


def test_the_identity_note_lists_the_three_kinds_separately():
    note = _identity_note(
        BatchIdentityMismatch(missing=["li_id:1"], extra=["li_id:2"], duplicated=["li_id:3"])
    )

    assert "Missing" in note and "'li_id:1'" in note
    assert "do not invent" in note and "'li_id:2'" in note
    assert "more than once" in note and "'li_id:3'" in note


def test_a_transport_failure_says_which_batch_it_was():

    class _RateLimited:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._boom))

        def _boom(self, **kwargs):
            err = RuntimeError("Rate limit reached")
            err.status_code = 429
            raise err

    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("x", external_id="a", days_ago=0))

    with pytest.raises(LlmCallFailed) as err:
        assess_batch([a], facts={}, config=load_scoring(), client=_RateLimited())

    assert err.value.status_code == 429
    assert err.value.company_keys == [company_key(a)]
    assert isinstance(err.value, LlmRequestFailed)


def test_every_request_carries_our_own_timeout():
    a = _cluster(CompanyRef("Lumora", "111", None, None), _signal("real text", external_id="a", days_ago=0))
    client = _ScriptedClient([[_row(company_key(a), evidence_quotes=["real text"])]])

    assess_batch([a], facts={}, config=load_scoring(), client=client)

    assert client.kwargs[0]["timeout"] == load_scoring().request_timeout_seconds


def test_a_third_party_mention_is_not_marked_as_this_company_speaking():
    signal = _signal("Samsung's new watches score your heart", external_id="a", days_ago=0)
    cluster = _cluster(CompanyRef("Samsung", "111", None, None), signal)

    item = _brief(cluster)["evidence"][0]

    assert item["speaker"] == "Someone"
    assert item["speaker_is_this_company"] is False


def test_the_author_channel_is_marked_as_this_company_speaking():
    signal = _signal("We just wrapped our Kickstarter", external_id="a", days_ago=0)
    ref = CompanyRef("Tagwise", "111", None, None)
    cluster = CompanyCluster(
        ref=ref, candidates=[Candidate(company=ref, lead_type=LeadType.AUTHOR, signal=signal)]
    )

    assert _brief(cluster)["evidence"][0]["speaker_is_this_company"] is True


def test_a_repost_credits_the_original_author_not_the_reposter():
    signal = _repost_signal(
        outer="So cool to see this",
        inner="We just wrapped our Kickstarter",
        external_id="a",
        days_ago=0,
    )
    ref = CompanyRef("Tagwise", "111", None, None)
    cluster = CompanyCluster(
        ref=ref,
        candidates=[Candidate(company=ref, lead_type=LeadType.REPOST_AUTHOR, signal=signal)],
    )

    outer, inner = _brief(cluster)["evidence"]

    assert outer["speaker"] == "Someone"
    assert outer["speaker_is_this_company"] is False
    assert inner["speaker"] == "Jane Doe"
    assert inner["speaker_headline"] == "Founder at Tagwise"
    assert inner["speaker_is_this_company"] is True


def test_an_answer_with_no_quotes_does_not_pass_the_gate():
    cluster = _cluster(
        CompanyRef("Lumora", "111", None, None), _signal("real text", external_id="a", days_ago=0)
    )

    _, problems = _check_content(_llm(evidence_quotes=()), cluster)

    assert [p.kind for p in problems] == ["no_quote"]


def test_a_blank_quote_does_not_count_as_evidence():
    cluster = _cluster(
        CompanyRef("Lumora", "111", None, None), _signal("real text", external_id="a", days_ago=0)
    )

    _, problems = _check_content(_llm(evidence_quotes=("",)), cluster)

    assert [p.kind for p in problems] == ["no_quote"]


def test_a_fabricated_quote_is_reported_verbatim():
    cluster = _cluster(
        CompanyRef("Lumora", "111", None, None), _signal("real text", external_id="a", days_ago=0)
    )

    _, problems = _check_content(_llm(evidence_quotes=("they raised a Series A",)), cluster)

    assert [(p.kind, p.detail) for p in problems] == [("fabricated_quote", "they raised a Series A")]


def test_a_quote_the_model_tidied_up_is_recovered_not_discarded():
    text = "Wirelane delivers end-to-end ODM solutions,\nfor enterprise partners."
    cluster = _cluster(CompanyRef("Wirelane", "111", None, None), _signal(text, external_id="a", days_ago=0))

    for tidied in (
        "Wirelane delivers end-to-end ODM solutions",
        "Wirelane delivers end-to-end ODM solutions",
        "Wirelane delivers end-to-end ODM solutions,",
        "ODM solutions, for enterprise partners",
    ):
        checked, problems = _check_content(_llm(evidence_quotes=(tidied,)), cluster)
        assert problems == [], f"{tidied!r} was wrongly flagged as fabricated"
        assert checked.evidence_quotes[0] in text


def test_a_real_fabrication_still_does_not_get_through():
    text = "Wirelane delivers end-to-end ODM solutions for enterprise partners."
    cluster = _cluster(CompanyRef("Wirelane", "111", None, None), _signal(text, external_id="a", days_ago=0))

    for made_up in (
        "Wirelane delivers end-to-end OEM solutions",
        "Wirelane delivers ODM solutions",
        "Wirelane is raising a Series A",
        "for enterprise partners Wirelane delivers",
    ):
        _, problems = _check_content(_llm(evidence_quotes=(made_up,)), cluster)
        assert [p.kind for p in problems] == [AssessmentProblem.FABRICATED_QUOTE], made_up


def test_a_blank_quote_next_to_a_real_one_does_not_trigger_a_retry():
    cluster = _cluster(
        CompanyRef("Lumora", "111", None, None), _signal("real text", external_id="a", days_ago=0)
    )

    checked, problems = _check_content(_llm(evidence_quotes=("", "real text")), cluster)

    assert problems == []
    assert checked.evidence_quotes == ("real text",)


def test_a_quote_from_another_company_is_still_a_fabrication():
    a = _cluster(
        CompanyRef("Lumora", "111", None, None),
        _signal("Lumora wrapped its Kickstarter", external_id="a", days_ago=0),
    )
    b = _cluster(
        CompanyRef("Venturo", "222", None, None),
        _signal("Venturo shipped its first batch", external_id="b", days_ago=0),
    )

    _, problems = _check_content(_llm(evidence_quotes=("Venturo shipped its first batch",)), a)

    assert [p.kind for p in problems] == [AssessmentProblem.FABRICATED_QUOTE]
    assert _check_content(_llm(evidence_quotes=("Venturo shipped its first batch",)), b)[1] == []


def test_the_retry_note_groups_by_kind_and_sorts():
    note = _retry_note(
        {
            "li_id:222": [Complaint("no_quote", "no verbatim quote survived the check")],
            "li_id:111": [
                Complaint("fabricated_quote", "shipping in Q4"),
                Complaint("fabricated_quote", "raising a Series A"),
            ],
        }
    )

    assert note == _retry_note(
        {
            "li_id:111": [
                Complaint("fabricated_quote", "raising a Series A"),
                Complaint("fabricated_quote", "shipping in Q4"),
            ],
            "li_id:222": [Complaint("no_quote", "no verbatim quote survived the check")],
        }
    )
    assert note.index("li_id:111: 'raising a Series A'") < note.index("li_id:111: 'shipping in Q4'")
    assert "NOT verbatim substrings" in note
    assert "without a single usable quote" in note


def _two_per_batch() -> ScoringConfig:
    return ScoringConfig(**{**load_scoring().__dict__, "batch_size": 2})


def test_the_second_round_only_asks_about_the_companies_that_failed():
    good = _cluster(
        CompanyRef("Tagwise", "111", None, None), _signal("we wrapped it", external_id="a", days_ago=0)
    )
    bad = _cluster(
        CompanyRef("Venturo", "222", None, None), _signal("they shipped", external_id="b", days_ago=0)
    )
    client = _ScriptedClient(
        [
            [
                _row(company_key(good), evidence_quotes=["we wrapped it"]),
                _row(company_key(bad), evidence_quotes=["raising a Series A"]),
            ],
            [_row(company_key(bad), evidence_quotes=["they shipped"])],
        ]
    )

    settled, discarded = assess_batch([good, bad], facts={}, config=_two_per_batch(), client=client)

    assert set(settled) == {company_key(good), company_key(bad)}
    assert discarded == {}
    assert company_key(good) in client.users[0]
    assert company_key(good) not in client.users[1]
    assert company_key(bad) in client.users[1]


def test_a_company_that_keeps_making_things_up_is_handed_back_not_scored():
    good = _cluster(
        CompanyRef("Tagwise", "111", None, None), _signal("we wrapped it", external_id="a", days_ago=0)
    )
    bad = _cluster(
        CompanyRef("Venturo", "222", None, None), _signal("they shipped", external_id="b", days_ago=0)
    )
    client = _ScriptedClient(
        [
            [
                _row(company_key(good), evidence_quotes=["we wrapped it"]),
                _row(company_key(bad), evidence_quotes=["raising a Series A"]),
            ],
            [_row(company_key(bad), evidence_quotes=["still made up"])],
        ]
    )

    settled, discarded = assess_batch([good, bad], facts={}, config=_two_per_batch(), client=client)

    assert set(settled) == {company_key(good)}
    assert discarded == {company_key(bad): ["still made up"]}


def test_a_wrong_company_set_re_asks_the_whole_batch():
    a = _cluster(
        CompanyRef("Tagwise", "111", None, None), _signal("we wrapped it", external_id="a", days_ago=0)
    )
    b = _cluster(
        CompanyRef("Venturo", "222", None, None), _signal("they shipped", external_id="b", days_ago=0)
    )
    client = _ScriptedClient(
        [
            [_row(company_key(a), evidence_quotes=["we wrapped it"])],
            [
                _row(company_key(a), evidence_quotes=["we wrapped it"]),
                _row(company_key(b), evidence_quotes=["they shipped"]),
            ],
        ]
    )

    settled, discarded = assess_batch([a, b], facts={}, config=_two_per_batch(), client=client)

    assert set(settled) == {company_key(a), company_key(b)}
    assert discarded == {}
    assert company_key(a) in client.users[1]
    assert company_key(b) in client.users[1]
    assert "did not cover exactly" in client.users[1]


def test_an_identity_retry_does_not_eat_the_evidence_budget():
    a = _cluster(
        CompanyRef("Tagwise", "111", None, None),
        _signal("we wrapped it", external_id="a", days_ago=0),
    )
    b = _cluster(
        CompanyRef("Venturo", "222", None, None),
        _signal("they shipped", external_id="b", days_ago=0),
    )
    client = _ScriptedClient(
        [
            [_row(company_key(a), evidence_quotes=["we wrapped it"])],
            [
                _row(company_key(a), evidence_quotes=["we wrapped it"]),
                _row(company_key(b), evidence_quotes=["raising a Series A"]),
            ],
            [_row(company_key(b), evidence_quotes=["they shipped"])],
        ]
    )

    settled, discarded = assess_batch([a, b], facts={}, config=_two_per_batch(), client=client)

    assert set(settled) == {company_key(a), company_key(b)}
    assert discarded == {}
    assert len(client.users) == 3
    assert company_key(a) not in client.users[2]


def test_the_two_budgets_add_up_they_do_not_multiply():
    config = load_scoring()
    a = _cluster(
        CompanyRef("Tagwise", "111", None, None),
        _signal("we wrapped it", external_id="a", days_ago=0),
    )
    client = _ScriptedClient(
        [
            [_row("li_id:999999", evidence_quotes=["nope"])],
            [_row(company_key(a), evidence_quotes=["made up"])],
            [_row(company_key(a), evidence_quotes=["still made up"])],
        ]
    )

    settled, discarded = assess_batch([a], facts={}, config=config, client=client)

    assert settled == {}
    assert discarded == {company_key(a): ["still made up"]}
    assert len(client.users) == 1 + config.identity_retries + config.content_retries


def test_a_company_set_that_stays_wrong_blows_up_after_the_identity_budget():
    a = _cluster(
        CompanyRef("Tagwise", "111", None, None),
        _signal("we wrapped it", external_id="a", days_ago=0),
    )
    client = _ScriptedClient(
        [
            [_row("li_id:999999", evidence_quotes=["nope"])],
            [_row("li_id:888888", evidence_quotes=["nope"])],
        ]
    )

    with pytest.raises(BatchIdentityMismatch):
        assess_batch([a], facts={}, config=load_scoring(), client=client)

    assert len(client.users) == 1 + load_scoring().identity_retries


def test_a_batch_bigger_than_the_config_blows_up():
    clusters = [
        _cluster(CompanyRef(f"C{i}", str(i), None, None), _signal("x", external_id=str(i), days_ago=0))
        for i in range(4)
    ]
    config = ScoringConfig(**{**load_scoring().__dict__, "batch_size": 3})

    with pytest.raises(ValueError, match="more than batch_size"):
        assess_batch(clusters, facts={}, config=config, client=_ScriptedClient([]))


def test_a_truncated_answer_names_batch_size_instead_of_a_json_error():
    a = _cluster(CompanyRef("Tagwise", "111", None, None), _signal("x", external_id="a", days_ago=0))
    client = _ScriptedClient([[_row(company_key(a))]], finish_reason="length")

    with pytest.raises(LlmCallFailed, match="batch_size") as err:
        assess_batch([a], facts={}, config=load_scoring(), client=client)

    assert err.value.company_keys == [company_key(a)]
    assert isinstance(err.value, LlmOutputUnusable)


class _PerRoundClient:
    def __init__(self, rounds: list[tuple[list[dict], str]]) -> None:
        self._rounds = list(rounds)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs) -> SimpleNamespace:
        rows, finish_reason = self._rounds.pop(0)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    message=SimpleNamespace(content=json.dumps({"assessments": rows}), refusal=None),
                )
            ]
        )


def _three_companies() -> list[CompanyCluster]:
    return [
        _cluster(CompanyRef(name, cid, None, None), _signal(f"{name} text", external_id=cid, days_ago=0))
        for name, cid in (("Lumora", "111"), ("Indigo", "222"), ("Venturo", "333"))
    ]


def test_one_unusable_batch_is_dropped_and_the_rest_still_score():
    a, b, c = _three_companies()
    config = ScoringConfig(**{**load_scoring().__dict__, "batch_size": 1, "max_unusable_batches": 3})
    client = _PerRoundClient(
        [
            ([_row(company_key(a), evidence_quotes=["Lumora text"])], "stop"),
            ([_row(company_key(b))], "length"),
            ([_row(company_key(c), evidence_quotes=["Venturo text"])], "stop"),
        ]
    )

    scored, discarded = analyze([a, b, c], facts={}, config=config, client=client, now=NOW)

    assert set(scored) == {company_key(a), company_key(c)}
    assert list(discarded) == [company_key(b)]
    assert discarded[company_key(b)][0].startswith(
        "the model gave no usable answer: output cut off at max_tokens"
    )


def test_too_many_unusable_batches_still_fail_the_run():
    a, b, c = _three_companies()
    config = ScoringConfig(**{**load_scoring().__dict__, "batch_size": 1, "max_unusable_batches": 1})
    client = _PerRoundClient(
        [
            ([_row(company_key(a))], "length"),
            ([_row(company_key(b))], "length"),
            ([_row(company_key(c), evidence_quotes=["Venturo text"])], "stop"),
        ]
    )

    with pytest.raises(LlmOutputUnusable):
        analyze([a, b, c], facts={}, config=config, client=client, now=NOW)


def test_a_request_failure_still_fails_the_run():

    class _RateLimited:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._boom))

        def _boom(self, **kwargs):
            err = RuntimeError("Rate limit reached")
            err.status_code = 429
            raise err

    a, b, c = _three_companies()
    config = ScoringConfig(**{**load_scoring().__dict__, "batch_size": 1})

    with pytest.raises(LlmRequestFailed):
        analyze([a, b, c], facts={}, config=config, client=_RateLimited(), now=NOW)


def test_the_prompt_carries_the_facts_whitelist():
    a = _cluster(CompanyRef("Lumora", "1", None, None), _signal("x", external_id="a", days_ago=0))
    user = build_messages([a], load_facts())[1]["content"]

    assert "COMPANY FACTS" in user
    assert "minimum order quantity" in user
    assert company_key(a) in user


def test_a_retry_hands_back_the_quotes_that_were_invented():
    a = _cluster(CompanyRef("Lumora", "1", None, None), _signal("x", external_id="a", days_ago=0))
    note = "NOT verbatim: they are raising a Series A"
    user = build_messages([a], load_facts(), retry_note=note)[1]["content"]

    assert user.endswith(note)


def test_the_schema_requires_every_field():
    item = RESPONSE_SCHEMA["schema"]["properties"]["assessments"]["items"]
    assert set(item["required"]) == set(item["properties"])
    assert item["additionalProperties"] is False
