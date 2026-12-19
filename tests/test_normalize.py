from __future__ import annotations

from datetime import UTC, datetime

import pytest

from discovery.normalize import (
    _query_terms,
    company_from_headline,
    content_hash,
    matched_terms,
    to_clusters,
    to_signal,
)
from models import (
    ActorType,
    Candidate,
    CompanyRef,
    IdentityUnresolvable,
    LeadType,
    RawSignal,
    RepostedFrom,
    Signal,
    SourceType,
)


def test_content_hash_ignores_what_changes_when_text_is_reposted():
    base = "We are looking for a manufacturing partner."
    assert content_hash(base) == content_hash("We  are looking\n\nfor a  manufacturing partner. ")
    assert content_hash(base) == content_hash(base.upper())
    assert content_hash("sensor​wearable") == content_hash("sensorwearable")
    assert content_hash("MOQ（500）") == content_hash("MOQ(500)")


def test_content_hash_keeps_links_and_hashtags_apart():
    assert content_hash("Our campaign is live! https://kickstarter.com/lumora") != content_hash(
        "Our campaign is live! https://kickstarter.com/roamtag"
    )
    assert content_hash("Shipping now #sensor") != content_hash("Shipping now #wearables")
    assert content_hash("Excited! 🎉") != content_hash("Excited! 🚀")


def test_query_terms_keeps_an_operator_free_query_as_one_term():
    assert _query_terms("looking for a hardware manufacturing partner") == (
        ("looking for a hardware manufacturing partner",),
        (),
    )


def test_query_terms_splits_on_operators_and_keeps_quoted_phrases_whole():
    assert _query_terms('(prototype OR "mass production") AND (sensor OR collar)') == (
        ("prototype", "mass production", "sensor", "collar"),
        (),
    )


def test_query_terms_puts_a_not_branch_in_the_second_group():
    assert _query_terms("sensor NOT hiring") == (("sensor",), ("hiring",))


def test_query_terms_takes_a_parenthesised_not_group():
    assert _query_terms('sensor AND wearable NOT (hiring OR "job opening")') == (
        ("sensor", "wearable"),
        ("hiring", "job opening"),
    )


def test_query_terms_refuses_what_it_cannot_parse():
    with pytest.raises(ValueError):
        _query_terms("")
    with pytest.raises(ValueError):
        _query_terms("AND OR ()")
    with pytest.raises(ValueError):
        _query_terms("NOT sensor")
    with pytest.raises(ValueError):
        _query_terms("sensor NOT hiring OR remote")
    with pytest.raises(ValueError):
        _query_terms("sensor NOT")
    with pytest.raises(ValueError):
        _query_terms("sensor NOT AND hiring")
    with pytest.raises(ValueError):
        _query_terms("sensor AND (collar")


def test_matched_terms_needs_a_real_word_boundary():
    q = "Kickstarter AND (sensor OR collar)"
    assert matched_terms("We produce sensory toys at scale.", q) == ()
    assert matched_terms("我们的 sensor耳机 已经量产", q) == ("sensor",)


def test_matched_terms_tolerates_line_breaks_and_hyphens_inside_a_phrase():
    q = 'Kickstarter AND (collar OR "item finder")'
    assert matched_terms("Our new item\nfinder ships in May.", q) == ("item finder",)
    assert matched_terms("The item-finder is done.", q) == ("item finder",)
    assert matched_terms("We are looking for a finder.", q) == ()


def test_matched_terms_returns_query_order_for_attribution():
    q = 'Kickstarter AND (collar OR "item finder")'
    text = "A item-finder for meetings, launching on Kickstarter."
    assert matched_terms(text, q) == ("Kickstarter", "item finder")


def test_matched_terms_empty_is_a_normal_result():
    assert matched_terms("Great launch, congrats to the whole team!", "Kickstarter AND sensor") == ()


def test_matched_terms_does_not_count_an_excluded_word_as_a_hit():
    query = "sensor NOT hiring"

    assert matched_terms("We are hiring an sensor engineer", query) == ("sensor",)
    assert matched_terms("We are hiring a backend engineer", query) == ()


def _raw(
    text: str,
    *,
    query: str,
    reposted_from: RepostedFrom | None = None,
    external_id: str = "1",
) -> RawSignal:
    return RawSignal(
        source="harvestapi_posts",
        source_type=SourceType.LINKEDIN_POST,
        external_id=external_id,
        url="https://www.linkedin.com/posts/x",
        text=text,
        query_search=query,
        actor_name="Someone",
        actor_headline="Founder",
        actor_url="https://www.linkedin.com/in/someone/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=(),
        reposted_from=reposted_from,
        observed_at=datetime(2026, 8, 21, tzinfo=UTC),
        raw={},
    )


def _reposted(text: str) -> RepostedFrom:
    return RepostedFrom(
        external_id="orig-1",
        url="https://www.linkedin.com/posts/orig",
        text=text,
        actor_name="Original Author",
        actor_headline="Founder",
        actor_url="https://www.linkedin.com/in/orig/",
        actor_type=ActorType.PROFILE,
        actor_company=None,
        mentioned_companies=(),
        observed_at=datetime(2026, 8, 20, tzinfo=UTC),
    )


def test_to_signal_counts_both_halves_of_a_repost():
    q = "Kickstarter AND (sensor OR collar)"
    original = "Launching our sensor wearable on Kickstarter next week."

    a = to_signal(_raw("So cool to see this", query=q, reposted_from=_reposted(original)))
    b = to_signal(_raw("We are looking for this too", query=q, reposted_from=_reposted(original)))

    assert a.matched_terms == ("Kickstarter", "sensor")
    assert a.content_hash != b.content_hash
    assert a.fact_hash == b.fact_hash


def test_thin_reposts_of_one_original_are_one_fact():
    q = "Kickstarter AND (sensor OR collar)"
    original = "Launching our sensor wearable on Kickstarter next week."

    a = to_signal(_raw("So cool to see this", query=q, reposted_from=_reposted(original)))
    b = to_signal(_raw("Congrats to the team", query=q, reposted_from=_reposted(original)))

    assert a.content_hash != b.content_hash
    assert a.fact_hash == b.fact_hash


def test_thin_reposts_of_different_originals_stay_apart():
    q = "Kickstarter AND (sensor OR collar)"

    a = to_signal(_raw("So cool", query=q, reposted_from=_reposted("original post A about sensor")))
    b = to_signal(_raw("So cool", query=q, reposted_from=_reposted("original post B about sensor")))

    assert a.fact_hash != b.fact_hash


def test_a_repost_that_says_something_of_its_own_is_its_own_fact():
    q = "Kickstarter AND (sensor OR collar)"
    original = "Launching our sensor wearable on Kickstarter next week."

    passing = to_signal(_raw("So cool to see this", query=q, reposted_from=_reposted(original)))
    speaking = to_signal(
        _raw("We are building our own collar too", query=q, reposted_from=_reposted(original))
    )

    assert speaking.fact_hash != passing.fact_hash


def test_a_thin_repost_and_the_original_itself_are_one_fact():
    q = "Kickstarter AND (sensor OR collar)"
    original = "Launching our sensor wearable on Kickstarter next week."

    itself = to_signal(_raw(original, query=q, external_id="orig-1"))
    repost = to_signal(
        _raw("So cool to see this", query=q, external_id="re-1", reposted_from=_reposted(original))
    )

    assert itself.fact_hash == repost.fact_hash


def test_to_signal_does_not_drop_anything():
    sig = to_signal(_raw("Congrats to the team!", query="Kickstarter AND sensor"))
    assert sig.matched_terms == ()
    assert sig.content_hash


def test_company_from_headline_extracts_on_an_explicit_marker():
    got = company_from_headline("Consultant | Low-Power Design at QUASAR Microdevices | More")
    assert got is not None
    assert got.name == "QUASAR Microdevices"
    assert got.linkedin_company_id is None
    assert got.linkedin_url is None
    assert got.domain is None
    assert got.is_weak_identity


def test_company_from_headline_ignores_an_email_address():
    assert company_from_headline("AI Training Platform ... reach us info@skillrung.io now") is None
    got = company_from_headline("Software Engineer @Verano | Webmaster")
    assert got is not None and got.name == "Verano"


def test_company_from_headline_rejects_prose_after_at():
    assert company_from_headline("Building Tech at the Intersection of AI, Devices, Design") is None
    got = company_from_headline("Engineer at The Quiet Company | Tunnels")
    assert got is not None and got.name == "The Quiet Company"


def test_company_from_headline_rejects_placeholders_and_unusable_names():
    assert company_from_headline("Sales + Ops @ Stealth Startup | Business Development") is None
    assert company_from_headline("Consultant at Self Employed") is None
    assert company_from_headline("Director @ X, Skyward Factory") is None
    assert company_from_headline("Senior Business Development Specialist") is None


def test_company_from_headline_does_not_read_commas_as_employers():
    assert company_from_headline("Co-founder & COO, TrustLabs | GRC Consulting Firm") is None
    got = company_from_headline("Chief Legal Officer, Corporate Secretary at Effectiva")
    assert got is not None and got.name == "Effectiva"


def test_company_from_headline_falls_back_to_a_legal_suffix():
    got = company_from_headline("Founder/CEO Tagwise Inc. | Safe-listening collars")
    assert got is not None and got.name == "Tagwise Inc."

    got = company_from_headline("Co-CEO bei Brenn Group GmbH & Co. KG")
    assert got is not None and got.name == "Brenn Group GmbH"

    got = company_from_headline("Owner, DKR Sales, Inc.")
    assert got is not None and got.name == "DKR Sales, Inc."

    assert company_from_headline("Tagwise Inc. | Safe-listening collars") is None


def test_company_from_headline_takes_the_first_marker():
    got = company_from_headline("Engineer at Intel | Advisor at Foo Labs")
    assert got is not None and got.name == "Intel"


def _cand(company: CompanyRef, lead_type: LeadType, external_id: str) -> Candidate:
    signal = Signal.from_raw(
        _raw("some post about sensor", query="Kickstarter AND sensor", external_id=external_id),
        content_hash=f"H-{external_id}",
        matched_terms=("sensor",),
        fact_hash=f"H-{external_id}",
    )
    return Candidate(company=company, lead_type=lead_type, signal=signal)


def test_to_clusters_groups_by_identity_key_and_keeps_order():
    lumora = CompanyRef("Lumora", "1", None, None)
    kesta = CompanyRef("KESTA", "2", None, None)
    clusters = to_clusters(
        [
            _cand(lumora, LeadType.MENTIONED, "a"),
            _cand(kesta, LeadType.MENTIONED, "b"),
            _cand(lumora, LeadType.MENTIONED, "c"),
        ]
    )
    assert [c.ref.name for c in clusters] == ["Lumora", "KESTA"]
    assert clusters[0].corroboration == 2


def test_to_clusters_absorbs_a_name_only_cluster_into_the_matching_strong_one():
    strong = CompanyRef("Fernway", "72000004", None, None)
    weak = CompanyRef("Fernway", None, None, None)

    clusters = to_clusters([_cand(strong, LeadType.MENTIONED, "a"), _cand(weak, LeadType.HEADLINE, "b")])

    assert len(clusters) == 1
    assert clusters[0].ref.linkedin_company_id == "72000004"
    assert clusters[0].lead_types == {LeadType.MENTIONED, LeadType.HEADLINE}
    assert clusters[0].corroboration == 2


def test_to_clusters_refuses_to_absorb_when_the_name_is_ambiguous():
    one = CompanyRef("Daydream", "111", None, None)
    two = CompanyRef("Daydream", "222", None, None)
    weak = CompanyRef("Daydream", None, None, None)

    clusters = to_clusters(
        [
            _cand(one, LeadType.MENTIONED, "a"),
            _cand(two, LeadType.MENTIONED, "b"),
            _cand(weak, LeadType.HEADLINE, "c"),
        ]
    )

    assert len(clusters) == 3
    assert any(c.ref.is_weak_identity for c in clusters)


def test_to_clusters_lets_an_unresolvable_identity_blow_up():
    nameless = CompanyRef("   ", None, None, None)
    with pytest.raises(IdentityUnresolvable):
        to_clusters([_cand(nameless, LeadType.MENTIONED, "a")])


def test_to_clusters_refuses_an_identity_tier_it_cannot_merge():
    slug_only = CompanyRef(
        name="Lumora",
        linkedin_company_id=None,
        linkedin_url="https://www.linkedin.com/company/lumora/",
        domain=None,
    )
    assert slug_only.identity_key == ("li_slug", "lumora")

    with pytest.raises(ValueError, match="identity tier"):
        to_clusters([_cand(slug_only, LeadType.MENTIONED, "a")])


def test_company_from_headline_rejects_a_fixed_phrase_after_the_marker():
    assert company_from_headline("Writer and independent scholar at large.") is None
    assert company_from_headline("Engineer at heart | Building things") is None

    got = company_from_headline("Director of Product at Large Format Displays")
    assert got is not None
    assert got.name == "Large Format Displays"
