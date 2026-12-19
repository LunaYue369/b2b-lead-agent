from __future__ import annotations

from datetime import UTC, datetime

import pytest

from discovery.prefilter import FilterRules, drop_candidates, drop_signals, load_rules
from models import (
    ActorType,
    Candidate,
    CandidateDropReason,
    CompanyRef,
    LeadType,
    RawSignal,
    RepostedFrom,
    Signal,
    SignalDropReason,
    SourceType,
)

RULES = FilterRules(
    require_relevance_signal=True,
    relevance_channels=("matched_terms", "mentioned_companies"),
    drop_seen_content_hash=True,
    hardware_store=("fire door", "CNC machining"),
    supplier_content=("Buying Guide", "How to Choose a"),
    off_topic=("sensory", "sensory toy"),
    drop_company_page_author=True,
    candidate_terms=(("supplier_headline", ("OEM/ODM", "Export Sales")),),
    not_a_buyer=(("413999", "Kickstarter"), ("5597", "Forbes")),
    max_mentions_per_post=4,
)


def _company(name: str, *, company_id: str | None = None) -> CompanyRef:
    return CompanyRef(name=name, linkedin_company_id=company_id, linkedin_url=None, domain=None)


def _signal(
    text: str = "plain text",
    *,
    external_id: str = "1",
    content_hash: str = "h1",
    matched_terms: tuple[str, ...] = ("sensor",),
    mentioned: tuple[CompanyRef, ...] = (),
    headline: str = "Founder",
    actor_type: ActorType = ActorType.PROFILE,
    reposted_from: RepostedFrom | None = None,
) -> Signal:
    raw = RawSignal(
        source="harvestapi_posts",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url="https://www.linkedin.com/posts/x",
        text=text,
        query_search="sensor AND manufacturer",
        actor_name="Someone",
        actor_headline=headline,
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=actor_type,
        actor_company=None,
        mentioned_companies=mentioned,
        reposted_from=reposted_from,
        observed_at=datetime(2026, 8, 27, tzinfo=UTC),
        raw={},
    )
    return Signal.from_raw(
        raw,
        content_hash=content_hash,
        matched_terms=matched_terms,
        fact_hash=content_hash,
    )


def _candidate(company: CompanyRef, lead_type: LeadType, signal: Signal | None = None) -> Candidate:
    return Candidate(company=company, lead_type=lead_type, signal=signal or _signal())


def test_a_mentioned_company_alone_is_enough_to_stay():
    signal = _signal(matched_terms=(), mentioned=(_company("Lumora"),))
    kept, drops = drop_signals([signal], rules=RULES)
    assert kept == (signal,)
    assert drops == ()


def test_matched_terms_alone_is_enough_to_stay():
    signal = _signal(matched_terms=("sensor",), mentioned=())
    kept, _ = drop_signals([signal], rules=RULES)
    assert kept == (signal,)


def test_no_channel_at_all_gets_dropped():
    signal = _signal(matched_terms=(), mentioned=())
    kept, drops = drop_signals([signal], rules=RULES)
    assert kept == ()
    assert [d.reason for d in drops] == [SignalDropReason.NO_RELEVANCE_SIGNAL]


def test_channels_can_be_narrowed_to_matched_terms_only():
    import dataclasses

    narrow = dataclasses.replace(RULES, relevance_channels=("matched_terms",))
    signal = _signal(matched_terms=(), mentioned=(_company("Lumora"),))
    kept, drops = drop_signals([signal], rules=narrow)
    assert kept == ()
    assert [d.reason for d in drops] == [SignalDropReason.NO_RELEVANCE_SIGNAL]


def test_rule_one_can_be_switched_off_entirely():
    import dataclasses

    off = dataclasses.replace(RULES, require_relevance_signal=False)
    signal = _signal(matched_terms=(), mentioned=())
    kept, drops = drop_signals([signal], rules=off)
    assert kept == (signal,)
    assert drops == ()


def test_unknown_channel_name_blows_up(tmp_path):
    path = tmp_path / "filters.yaml"
    path.write_text(
        "signal_level:\n"
        "  require_relevance_signal: true\n"
        "  relevance_channels: [matched_terms, mentiond_companies]\n"
        "  drop_seen_content_hash: true\n"
        "  hardware_store: []\n"
        "  supplier_content: []\n"
        "  off_topic: []\n"
        "candidate_level:\n"
        "  drop_company_page_author: true\n"
        "  supplier_headline: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="have no implementation"):
        load_rules(path)


def test_missing_config_key_blows_up(tmp_path):
    path = tmp_path / "filters.yaml"
    path.write_text(
        "signal_level:\n"
        "  require_relevance_signal: true\n"
        "  relevance_channels: [matched_terms]\n"
        "  hardware_store: []\n"
        "  supplier_content: []\n"
        "  off_topic: []\n"
        "candidate_level:\n"
        "  drop_company_page_author: true\n"
        "  supplier_headline: []\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError):
        load_rules(path)


def test_same_hash_twice_in_one_run_is_attributed_to_this_run():
    signal_a = _signal(external_id="1", content_hash="same")
    signal_b = _signal(external_id="2", content_hash="same")
    kept, drops = drop_signals([signal_a, signal_b], rules=RULES)
    assert kept == (signal_a,)
    assert [d.reason for d in drops] == [SignalDropReason.SEEN_HASH_IN_RUN]


def test_hash_seen_in_an_earlier_run_is_attributed_to_that_run():
    signal = _signal(content_hash="old")
    kept, drops = drop_signals([signal], rules=RULES, seen_content_hashes=frozenset({"old"}))
    assert kept == ()
    assert [d.reason for d in drops] == [SignalDropReason.SEEN_HASH_PRIOR_RUN]


def test_hash_left_by_an_earlier_query_in_this_run_is_attributed_to_this_run():
    signal = _signal(content_hash="from-query-one")
    kept, drops = drop_signals(
        [signal],
        rules=RULES,
        seen_content_hashes=frozenset({"old"}),
        run_seen=frozenset({"from-query-one"}),
    )
    assert kept == ()
    assert [d.reason for d in drops] == [SignalDropReason.SEEN_HASH_IN_RUN]


def test_both_seen_sets_block_but_are_attributed_apart():
    prior = _signal(external_id="1", content_hash="old")
    in_run = _signal(external_id="2", content_hash="from-query-one")
    kept, drops = drop_signals(
        [prior, in_run],
        rules=RULES,
        seen_content_hashes=frozenset({"old"}),
        run_seen=frozenset({"from-query-one"}),
    )
    assert kept == ()
    assert [d.reason for d in drops] == [
        SignalDropReason.SEEN_HASH_PRIOR_RUN,
        SignalDropReason.SEEN_HASH_IN_RUN,
    ]


def test_a_dropped_signal_does_not_occupy_its_hash():
    dropped = _signal(external_id="1", content_hash="same", text="Buying Guide")
    survivor = _signal(external_id="2", content_hash="same")
    kept, drops = drop_signals([dropped, survivor], rules=RULES)
    assert kept == (survivor,)
    assert [d.reason for d in drops] == [SignalDropReason.SUPPLIER_CONTENT]


def test_single_category_hit_is_attributed_to_that_category():
    signal = _signal(text="all about CNC machining today")
    _, drops = drop_signals([signal], rules=RULES)
    assert [d.reason for d in drops] == [SignalDropReason.HARDWARE_STORE]
    assert drops[0].detail == "CNC machining"


def test_multiple_terms_in_one_category_all_land_in_detail():
    signal = _signal(text="a Buying Guide, and also How to Choose a tag")
    _, drops = drop_signals([signal], rules=RULES)
    assert drops[0].reason == SignalDropReason.SUPPLIER_CONTENT
    assert drops[0].detail == "Buying Guide, How to Choose a"


def test_hits_across_categories_get_their_own_reason():
    signal = _signal(text="CNC machining plus a Buying Guide for sensory play")
    _, drops = drop_signals([signal], rules=RULES)
    assert drops[0].reason == SignalDropReason.MULTIPLE_RULE_HITS
    assert "hardware_store x1 (CNC machining)" in drops[0].detail
    assert "supplier_content x1 (Buying Guide)" in drops[0].detail
    assert "off_topic x1 (sensory)" in drops[0].detail


def test_every_dropped_signal_carries_exactly_one_reason():
    signals = [
        _signal(external_id="1", matched_terms=(), mentioned=()),
        _signal(external_id="2", text="CNC machining and a Buying Guide"),
        _signal(external_id="3", content_hash="dup"),
        _signal(external_id="4", content_hash="dup"),
    ]
    kept, drops = drop_signals(signals, rules=RULES)
    assert len(kept) + len(drops) == len(signals)
    assert len({d.external_id for d in drops}) == len(drops)


def test_company_page_post_drops_the_author_but_keeps_the_mentioned():
    signal = _signal(actor_type=ActorType.COMPANY)
    author = _candidate(_company("Some Accelerator", company_id="1"), LeadType.AUTHOR, signal)
    mentioned = _candidate(_company("New Fern Technologies", company_id="2"), LeadType.MENTIONED, signal)

    kept, drops = drop_candidates([author, mentioned], rules=RULES)
    assert kept == (mentioned,)
    assert [d.reason for d in drops] == [CandidateDropReason.COMPANY_PAGE_AUTHOR]
    assert drops[0].external_id == signal.external_id


def test_supplier_headline_never_touches_a_mentioned_candidate():
    signal = _signal(headline="OEM/ODM Export Sales Manager")
    supplier = _candidate(_company("Some Tracker Factory", company_id="1"), LeadType.HEADLINE, signal)
    buyer = _candidate(_company("Lumora", company_id="2"), LeadType.MENTIONED, signal)

    kept, drops = drop_candidates([supplier, buyer], rules=RULES)
    assert kept == (buyer,)
    assert [d.reason for d in drops] == [CandidateDropReason.SUPPLIER_HEADLINE]
    assert drops[0].detail == "OEM/ODM, Export Sales"


def test_repost_author_side_reads_the_original_authors_headline():
    original = RepostedFrom(
        external_id="orig-1",
        url="https://www.linkedin.com/posts/orig",
        text="the original text",
        actor_name="Original",
        actor_headline="OEM/ODM Sourcing Partner",
        actor_url="https://www.linkedin.com/in/orig/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=(),
        observed_at=datetime(2026, 8, 26, tzinfo=UTC),
    )
    signal = _signal(headline="Founder", reposted_from=original)
    candidate = _candidate(_company("Some Factory", company_id="1"), LeadType.REPOST_HEADLINE, signal)

    kept, drops = drop_candidates([candidate], rules=RULES)
    assert kept == ()
    assert [d.reason for d in drops] == [CandidateDropReason.SUPPLIER_HEADLINE]


def test_candidate_without_any_identity_is_dropped_not_raised():
    nameless = _candidate(_company("   "), LeadType.MENTIONED)
    kept, drops = drop_candidates([nameless], rules=RULES)
    assert kept == ()
    assert [d.reason for d in drops] == [CandidateDropReason.NO_IDENTITY]


def test_a_second_candidate_word_list_gets_its_own_attribution(monkeypatch):
    import dataclasses

    from discovery import prefilter

    monkeypatch.setitem(
        prefilter._CANDIDATE_TEXT_RULES,
        "banned_company_name",
        (CandidateDropReason.NO_IDENTITY, lambda candidate: candidate.company.name),
    )
    rules = dataclasses.replace(
        RULES,
        candidate_terms=RULES.candidate_terms + (("banned_company_name", ("Trading",)),),
    )
    candidate = _candidate(
        _company("Eastport Trading Co", company_id="1"),
        LeadType.HEADLINE,
        _signal(headline="OEM/ODM Manager"),
    )

    kept, drops = drop_candidates([candidate], rules=rules)
    assert kept == ()
    assert drops[0].reason == CandidateDropReason.MULTIPLE_RULE_HITS
    assert "supplier_headline x1 (OEM/ODM)" in drops[0].detail
    assert "no_identity x1 (Trading)" in drops[0].detail


def test_unknown_candidate_word_list_blows_up(tmp_path):
    path = tmp_path / "filters.yaml"
    path.write_text(
        "signal_level:\n"
        "  require_relevance_signal: true\n"
        "  relevance_channels: [matched_terms]\n"
        "  drop_seen_content_hash: true\n"
        "  hardware_store: []\n"
        "  supplier_content: []\n"
        "  off_topic: []\n"
        "candidate_level:\n"
        "  drop_company_page_author: true\n"
        "  supplier_headline: []\n"
        "  suplier_headlines: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="with no implementation"):
        load_rules(path)


def test_shipped_config_still_loads():
    rules = load_rules()
    assert rules.relevance_channels
    assert dict(rules.candidate_terms)["supplier_headline"]


def _many(n: int) -> tuple[CompanyRef, ...]:
    return tuple(_company(f"C{i}", company_id=str(1000 + i)) for i in range(n))


def test_a_post_mentioning_a_crowd_stops_being_a_lead_source():
    crowd = _many(5)
    signal = _signal(mentioned=crowd)
    kept, drops = drop_candidates([_candidate(c, LeadType.MENTIONED, signal) for c in crowd], rules=RULES)

    assert kept == ()
    assert {d.reason for d in drops} == {CandidateDropReason.MENTION_FANOUT}
    assert drops[0].detail == "5 mentions"


def test_a_handful_of_mentions_still_counts():
    few = _many(4)
    signal = _signal(mentioned=few)
    kept, drops = drop_candidates([_candidate(c, LeadType.MENTIONED, signal) for c in few], rules=RULES)

    assert len(kept) == 4
    assert drops == ()


def test_the_author_side_survives_a_crowded_post():
    crowd = _many(9)
    signal = _signal(mentioned=crowd)
    candidates = [_candidate(c, LeadType.MENTIONED, signal) for c in crowd]
    candidates.append(_candidate(_company("Tagwise"), LeadType.HEADLINE, signal))

    kept, drops = drop_candidates(candidates, rules=RULES)

    assert [c.company.name for c in kept] == ["Tagwise"]
    assert len(drops) == 9


def test_a_repost_counts_each_segment_on_its_own():
    inner_crowd = _many(9)
    original = RepostedFrom(
        external_id="orig",
        url="https://www.linkedin.com/posts/orig",
        text="a list of ten companies",
        actor_name="Someone Else",
        actor_headline="Editor",
        actor_url="https://www.linkedin.com/in/else/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=inner_crowd,
        observed_at=datetime(2026, 8, 26, tzinfo=UTC),
    )
    outer = _company("Tagwise", company_id="106000010")
    signal = _signal(mentioned=(outer,), reposted_from=original)

    candidates = [_candidate(outer, LeadType.MENTIONED, signal)]
    candidates += [_candidate(c, LeadType.REPOST_MENTIONED, signal) for c in inner_crowd]

    kept, drops = drop_candidates(candidates, rules=RULES)

    assert [c.company.name for c in kept] == ["Tagwise"]
    assert {d.reason for d in drops} == {CandidateDropReason.MENTION_FANOUT}
    assert drops[0].detail == "9 mentions"


def test_a_crowdfunding_platform_mention_is_not_a_lead():
    kickstarter = _company("Kickstarter", company_id="413999")
    kept, drops = drop_candidates([_candidate(kickstarter, LeadType.MENTIONED)], rules=RULES)

    assert kept == ()
    assert drops[0].reason == CandidateDropReason.NOT_A_BUYER
    assert drops[0].detail == "Kickstarter"


def test_a_big_brand_is_not_cut_here():
    samsung = _company("Samsung Electronics", company_id="1753")
    kept, drops = drop_candidates([_candidate(samsung, LeadType.MENTIONED)], rules=RULES)

    assert len(kept) == 1
    assert drops == ()


def test_a_candidate_without_an_id_is_left_alone():
    no_id = _company("Kickstarter")
    kept, drops = drop_candidates([_candidate(no_id, LeadType.HEADLINE)], rules=RULES)

    assert len(kept) == 1
    assert drops == ()


def test_blocking_one_mention_does_not_kill_the_others_from_that_post():
    mentioned = (
        _company("Kickstarter", company_id="413999"),
        _company("Tagwise", company_id="106000010"),
    )
    signal = _signal(mentioned=mentioned)
    candidates = [_candidate(c, LeadType.MENTIONED, signal) for c in mentioned]

    kept, drops = drop_candidates(candidates, rules=RULES)

    assert [c.company.name for c in kept] == ["Tagwise"]
    assert [d.reason for d in drops] == [CandidateDropReason.NOT_A_BUYER]


def test_the_config_ids_survive_being_written_without_quotes():
    rules = load_rules()

    assert all(isinstance(company_id, str) for company_id, _ in rules.not_a_buyer)
    assert any(name == "Kickstarter" for _, name in rules.not_a_buyer)


def test_rules_stay_hashable():
    assert hash(RULES) == hash(RULES)
    assert len({RULES, RULES}) == 1
