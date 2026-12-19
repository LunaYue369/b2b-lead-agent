from __future__ import annotations

from datetime import UTC, datetime

import pytest

from models import (
    ActorType,
    Assessment,
    Candidate,
    CandidateDropReason,
    CompanyCluster,
    CompanyRef,
    DeterministicScores,
    ExecutionCounters,
    IdentityUnresolvable,
    LeadType,
    LlmAssessment,
    RawSignal,
    RepostedFrom,
    Signal,
    SignalDropReason,
    SourceType,
    linkedin_company_slug,
    locate_quote,
    normalize_company_name,
    unverified_quotes,
)


def test_identity_key_ladder_order():
    URL = "https://www.linkedin.com/company/newfern-inc/"

    full = CompanyRef("New Fern Technologies", "106000010", URL, "newfern.io")
    assert full.identity_key == ("li_id", "106000010")

    no_id = CompanyRef("New Fern Technologies", None, URL, "newfern.io")
    assert no_id.identity_key == ("li_slug", "newfern-inc")

    only_domain = CompanyRef("New Fern Technologies", None, None, "https://WWW.NewFern.io/about")
    assert only_domain.identity_key == ("domain", "newfern.io")

    only_name = CompanyRef("New Fern Technologies, Inc.", None, None, None)
    assert only_name.identity_key == ("name", "new fern technologies")


def test_identity_unresolvable_raises_instead_of_guessing():
    with pytest.raises(IdentityUnresolvable):
        _ = CompanyRef("   ", None, None, None).identity_key


def test_weak_identity_flag():
    assert CompanyRef("Lumora", None, None, None).is_weak_identity is True
    assert CompanyRef("Lumora", "123", None, None).is_weak_identity is False


def test_normalize_company_name_strips_legal_suffix_only():
    assert normalize_company_name("Lumora Inc.") == "lumora"
    assert normalize_company_name("KT Manufacturing (M) SDN BHD") == "kt manufacturing m"
    assert normalize_company_name("New Fern Technologies") == "new fern technologies"
    assert normalize_company_name("New Fern") == "new fern"
    assert normalize_company_name("New Fern Technologies") != normalize_company_name("New Fern")


def test_linkedin_slug_extraction_does_not_guess():
    assert linkedin_company_slug("https://www.linkedin.com/company/newfern-inc/") == "newfern-inc"
    assert linkedin_company_slug("https://linkedin.com/company/Lumora?trk=x") == "lumora"
    assert linkedin_company_slug("https://www.linkedin.com/in/some-person/") is None


def test_merge_fills_gaps_and_refuses_different_companies():
    a = CompanyRef("Lumora", None, "https://www.linkedin.com/company/lumora/", None)
    b = CompanyRef("Lumora", None, "https://www.linkedin.com/company/lumora/", "lumora.com")
    assert a.merge(b).domain == "lumora.com"

    other = CompanyRef("KESTA", None, "https://www.linkedin.com/company/kesta/", None)
    with pytest.raises(ValueError):
        a.merge(other)


def _reposted(
    text: str,
    actor_type: ActorType = ActorType.COMPANY,
    external_id: str = "orig-1",
) -> RepostedFrom:
    return RepostedFrom(
        external_id=external_id,
        url="https://www.linkedin.com/posts/orig",
        text=text,
        actor_name="ORBINEXai",
        actor_headline="Industrial technology",
        actor_url="https://www.linkedin.com/company/orbinexai/",
        actor_type=actor_type,
        actor_company=CompanyRef("ORBINEXai", "120000006", None, None),
        mentioned_companies=(),
        observed_at=datetime(2026, 8, 20, tzinfo=UTC),
    )


def _raw(
    text: str,
    external_id: str = "1",
    actor_type: ActorType = ActorType.PROFILE,
    reposted_from: RepostedFrom | None = None,
    query_search: str = "wearable AND (collar OR sensor OR gps)",
    actor_headline: str = "Founder",
) -> RawSignal:
    return RawSignal(
        source="harvestapi_posts",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url="https://www.linkedin.com/posts/x",
        text=text,
        query_search=query_search,
        actor_name="Someone",
        actor_headline=actor_headline,
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=actor_type,
        actor_company=None,
        mentioned_companies=(),
        reposted_from=reposted_from,
        observed_at=datetime(2026, 8, 21, tzinfo=UTC),
        raw={},
    )


def test_signal_from_raw_copies_every_field():
    raw = _raw("we are looking for a manufacturing partner")
    sig = Signal.from_raw(raw, content_hash="abc", matched_terms=("collar",), fact_hash="abc")
    assert sig.external_id == raw.external_id
    assert sig.actor_headline == raw.actor_headline
    assert sig.observed_at == raw.observed_at
    assert sig.content_hash == "abc"
    assert sig.matched_terms == ("collar",)


def test_quotable_texts_covers_both_halves_of_a_repost():
    plain = _raw("my own post")
    assert plain.quotable_texts == ("my own post",)

    shared = _raw("So cool to see this", reposted_from=_reposted("big news: Scorelift"))
    assert shared.quotable_texts == ("So cool to see this", "big news: Scorelift")


def _cluster(ref: CompanyRef, *signals: Signal, lead_type: LeadType = LeadType.MENTIONED):
    return CompanyCluster(
        ref=ref,
        candidates=[Candidate(company=ref, lead_type=lead_type, signal=s) for s in signals],
    )


def test_cluster_keeps_which_channel_each_piece_of_evidence_came_from():
    ref = CompanyRef("Lumora", "1", None, None)
    mine = Signal.from_raw(
        _raw("we are looking for a contract manufacturer", "a"),
        content_hash="H1",
        matched_terms=("x",),
        fact_hash="H1",
    )
    theirs = Signal.from_raw(
        _raw("congrats to Lumora on a funded campaign", "b"),
        content_hash="H2",
        matched_terms=("x",),
        fact_hash="H2",
    )
    cluster = CompanyCluster(
        ref=ref,
        candidates=[
            Candidate(company=ref, lead_type=LeadType.HEADLINE, signal=mine),
            Candidate(company=ref, lead_type=LeadType.MENTIONED, signal=theirs),
        ],
    )

    assert cluster.lead_types == {LeadType.HEADLINE, LeadType.MENTIONED}
    by_row = {c.signal.row_key: c.lead_type for c in cluster.candidates}
    assert by_row[mine.row_key] == LeadType.HEADLINE
    assert by_row[theirs.row_key] == LeadType.MENTIONED


def test_cluster_counts_one_row_once_even_from_two_channels():
    ref = CompanyRef("ventureLAB", "1", None, None)
    one = Signal.from_raw(
        _raw("a post from our company page", "a"),
        content_hash="H1",
        matched_terms=("x",),
        fact_hash="H1",
    )
    cluster = CompanyCluster(
        ref=ref,
        candidates=[
            Candidate(company=ref, lead_type=LeadType.AUTHOR, signal=one),
            Candidate(company=ref, lead_type=LeadType.MENTIONED, signal=one),
        ],
    )

    assert len(cluster.candidates) == 2
    assert cluster.lead_types == {LeadType.AUTHOR, LeadType.MENTIONED}
    assert len(cluster.signals) == 1
    assert cluster.corroboration == 1


def test_row_key_keeps_the_same_post_from_two_queries_apart():
    a = Signal.from_raw(
        _raw("the same post", "post-1", query_search="wearable AND sensor"),
        content_hash="H1",
        matched_terms=("x",),
        fact_hash="H1",
    )
    b = Signal.from_raw(
        _raw("the same post", "post-1", query_search="Kickstarter AND sensor"),
        content_hash="H1",
        matched_terms=("x",),
        fact_hash="H1",
    )

    assert a.external_id == b.external_id
    assert a.row_key != b.row_key
    assert a.fact_hash == b.fact_hash


def test_event_at_uses_the_original_post_not_the_repost():
    plain = _raw("my own post")
    assert plain.event_at == plain.observed_at

    shared = _raw("So cool to see this", reposted_from=_reposted("the original post"))
    assert shared.observed_at == datetime(2026, 8, 21, tzinfo=UTC)
    assert shared.event_at == datetime(2026, 8, 20, tzinfo=UTC)


def test_unverified_quotes_accepts_quote_from_reposted_original():
    cluster = _cluster(
        CompanyRef("Scorelift", "107000005", None, None),
        Signal.from_raw(
            _raw(
                "So cool to see this",
                reposted_from=_reposted("big news: Scorelift is becoming Note Garden!"),
            ),
            content_hash="H1",
            matched_terms=("Scorelift",),
            fact_hash="H1",
        ),
    )
    real = LlmAssessment(
        icp_fit=8,
        signal_strength=7,
        seniority=6,
        moq_fit=7,
        analysis="the original post is the company's own rename announcement",
        evidence_quotes=("Scorelift is becoming Note Garden",),
    )
    assert unverified_quotes(real, cluster) == []

    fake = LlmAssessment(
        icp_fit=8,
        signal_strength=7,
        seniority=6,
        moq_fit=7,
        analysis="made up",
        evidence_quotes=("they are raising a Series A",),
    )
    assert unverified_quotes(fake, cluster) == ["they are raising a Series A"]


def test_corroboration_counts_distinct_content_not_signals():
    cluster = _cluster(
        CompanyRef("Lumora", "1", None, None),
        Signal.from_raw(
            _raw("same story", "a"),
            content_hash="H1",
            matched_terms=("x",),
            fact_hash="H1",
        ),
        Signal.from_raw(
            _raw("same story", "b"),
            content_hash="H1",
            matched_terms=("x",),
            fact_hash="H1",
        ),
        Signal.from_raw(
            _raw("другой", "c"),
            content_hash="H2",
            matched_terms=("x",),
            fact_hash="H2",
        ),
    )
    assert len(cluster.signals) == 3
    assert cluster.corroboration == 2


def test_unverified_quotes_catches_paraphrase():
    cluster = _cluster(
        CompanyRef("Lumora", "1", None, None),
        Signal.from_raw(
            _raw("Now the hard part: finding a manufacturing partner for a 500-unit run."),
            content_hash="H1",
            matched_terms=("manufacturing",),
            fact_hash="H1",
        ),
    )
    llm = LlmAssessment(
        icp_fit=8,
        signal_strength=9,
        seniority=7,
        moq_fit=9,
        analysis="just finished crowdfunding and says outright it needs a manufacturing partner",
        evidence_quotes=(
            "finding a manufacturing partner",
            "they are searching for a factory partner",
        ),
    )
    bad = unverified_quotes(llm, cluster)
    assert bad == ["they are searching for a factory partner"]

    ok = Assessment(llm=llm, det=DeterministicScores(recency=9, reachability=6, corroboration=2), score=81)
    assert ok.score == 81


def _counters(**kw) -> ExecutionCounters:
    base = dict(
        raw_result_count=120,
        billed_item_count=240,
        unique_company_count=10,
        researchable_lead_count=6,
        cooldown_skipped_count=3,
        excluded_skipped_count=1,
        novel_lead_count=4,
        qualified_lead_count=2,
    )
    base.update(kw)
    return ExecutionCounters(**base)


def test_counters_ok():
    _counters().check()


def test_counters_catch_triage_mismatch():
    with pytest.raises(ValueError, match="triage counts do not add up"):
        _counters(cooldown_skipped_count=2).check()


def test_counters_catch_impossible_qualified():
    with pytest.raises(ValueError, match="cannot exceed"):
        _counters(qualified_lead_count=7).check()


def test_counters_catch_novel_overflow():
    with pytest.raises(ValueError, match="cannot exceed"):
        _counters(novel_lead_count=11).check()


def test_check_always_skips_what_only_holds_after_a_full_run():
    half_done = _counters(cooldown_skipped_count=2)
    with pytest.raises(ValueError, match="triage counts do not add up"):
        half_done.check()
    half_done.check_always()


def test_check_always_still_catches_the_two_unconditional_ones():
    with pytest.raises(ValueError, match="cannot exceed"):
        _counters(qualified_lead_count=7).check_always()
    with pytest.raises(ValueError, match="cannot exceed"):
        _counters(novel_lead_count=11).check_always()


def test_counters_drop_reasons_must_reconcile():
    c = _counters(signal_dropped_count=2, candidate_dropped_count=1)
    c.bump_drop(SignalDropReason.NO_RELEVANCE_SIGNAL)
    c.bump_drop(SignalDropReason.SEEN_HASH_IN_RUN)
    with pytest.raises(ValueError, match="drop_reasons total"):
        c.check()
    c.bump_drop(CandidateDropReason.SUPPLIER_HEADLINE)
    c.check()


def test_drop_reason_enums_stay_disjoint():
    assert not ({str(r) for r in SignalDropReason} & {str(r) for r in CandidateDropReason})


def _headline_cluster(text: str, headline: str) -> CompanyCluster:
    return _cluster(
        CompanyRef("New Fern Technologies", "106000010", None, None),
        Signal.from_raw(
            _raw(text, actor_headline=headline),
            content_hash="H1",
            matched_terms=("collar",),
            fact_hash="H1",
        ),
    )


def test_a_quote_from_the_speaker_headline_is_not_a_hallucination():
    cluster = _headline_cluster(
        "Seeing this from the Singalo team means a lot. The division of labour is the whole point.",
        "Founder & CEO, New Fern Technologies | Roamly is a clip-on GPS tag "
        "that turns any collar into a tracker | Patent",
    )
    quoted = LlmAssessment(
        icp_fit=8,
        signal_strength=6,
        seniority=9,
        moq_fit=8,
        analysis="the founder posts in person, builds a clip-on GPS tag, still prototyping",
        evidence_quotes=("Roamly is a clip-on GPS tag that turns any collar into a tracker",),
    )
    assert unverified_quotes(quoted, cluster) == []
    assert (
        locate_quote("clip-on GPS tag that turns any collar into a tracker", cluster)
        == "clip-on GPS tag that turns any collar into a tracker"
    )


def test_the_gate_did_not_get_loose_when_headlines_were_allowed():
    cluster = _headline_cluster(
        "Seeing this from the Singalo team means a lot.",
        "Founder & CEO, New Fern Technologies | Roamly is a clip-on GPS tag",
    )
    fake = LlmAssessment(
        icp_fit=8,
        signal_strength=7,
        seniority=6,
        moq_fit=7,
        analysis="made up",
        evidence_quotes=("they are raising a Series A",),
    )
    assert unverified_quotes(fake, cluster) == ["they are raising a Series A"]


def test_body_text_wins_when_the_same_sentence_sits_in_both():
    sentence = "Roamly turns any collar into a tracker"
    cluster = _headline_cluster(
        f"Big update. {sentence}. Shipping in Q4.",
        f"Founder & CEO | {sentence.upper()} | Patent",
    )
    assert locate_quote(sentence, cluster) == sentence


def test_an_empty_headline_is_not_a_source():
    cluster = _headline_cluster("Some post body", "")
    signal = cluster.signals[0]
    assert signal.quotable_headlines == ()


def test_the_original_authors_headline_counts_too():
    cluster = _cluster(
        CompanyRef("ORBINEXai", "1", None, None),
        Signal.from_raw(
            _raw("So cool to see this", reposted_from=_reposted("big news")),
            content_hash="H1",
            matched_terms=("x",),
            fact_hash="H1",
        ),
    )
    signal = cluster.signals[0]
    assert signal.quotable_headlines == ("Founder", "Industrial technology")
    assert locate_quote("Industrial technology", cluster) == "Industrial technology"


def test_off_category_is_only_a_hard_zero():
    from models.scoring import LlmAssessment

    def llm(icp):
        return LlmAssessment(
            icp_fit=icp,
            signal_strength=8,
            seniority=8,
            moq_fit=8,
            analysis="x",
            evidence_quotes=("y",),
        )

    assert llm(0).off_category is True
    assert llm(1).off_category is False
    assert llm(10).off_category is False


def test_a_straight_apostrophe_still_finds_the_curly_one_in_the_original():
    original = "Northpaw\u2019s end\u2013to\u2013end sensor push is driving demand"
    cluster = _cluster(
        CompanyRef("Lumora", "1", None, None),
        Signal.from_raw(_raw(original), content_hash="H1", matched_terms=("sensor",), fact_hash="H1"),
    )

    expected = "Northpaw\u2019s end\u2013to\u2013end sensor push"
    assert locate_quote("Northpaw's end-to-end sensor push", cluster) == expected
    plain = _cluster(
        CompanyRef("Lumora", "1", None, None),
        Signal.from_raw(
            _raw("we're shipping in May"), content_hash="H2", matched_terms=("x",), fact_hash="H2"
        ),
    )
    assert locate_quote("we\u2019re shipping in May", plain) == "we're shipping in May"


def test_folding_punctuation_does_not_let_a_rewritten_word_through():
    cluster = _cluster(
        CompanyRef("VISTAR", "1", None, None),
        Signal.from_raw(
            _raw("we are beyond excited to push the limits of this incredible hardware"),
            content_hash="H1",
            matched_terms=("hardware",),
            fact_hash="H1",
        ),
    )
    assert locate_quote("we're beyond excited to push the limits", cluster) is None
