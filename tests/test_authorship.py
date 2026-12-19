from __future__ import annotations

import datetime as dt

import pytest

from discovery.authorship import classify_author, job_matches_lead, name_too_common, pick_current_job
from models import AuthorKind, AuthorRef, CurrentJob, LeadForContacts

COMMON = frozenset({"air", "fever", "nothing"})
WHEN = dt.datetime(2026, 9, 21, tzinfo=dt.UTC)


def _lead(lead_id, display, normalized, company_id, slug, kind="li_id"):
    return LeadForContacts(
        lead_id=lead_id,
        display_name=display,
        normalized_name=normalized,
        identity_kind=kind,
        linkedin_company_id=company_id,
        linkedin_slug=slug,
        domain=None,
    )


def _author(signal_id, name, headline, url, *, company=False, role="poster"):
    return AuthorRef(
        signal_id=signal_id,
        role=role,
        name=name,
        headline=headline,
        url=url,
        is_company_page=company,
        post_url="https://www.linkedin.com/posts/x",
        event_at=WHEN,
    )


TRAILPUP = _lead(1388, "Trailpup", "trailpup", "11000008", "trailpup")
TAGWISE = _lead(1281, "Tagwise Inc.", "tagwise", None, None, kind="name")
HARBOR = _lead(1334, "Harbor&Pine", "harbor&pine", "10500007", "harbor&pine")
PETLUME = _lead(1341, "Petlume", "petlume", "18000001", "petlumetrackers")
ROAMTAG = _lead(1285, "Roamtag", "roamtag", "11000002", "roamtag")
QBX_NORDIC = _lead(1286, "QBX Nordic", "qbx nordic", "103000003", "qbx-nordic-company")
NEW_FERN = _lead(1289, "New Fern Technologies", "new fern technologies", "106000010", "newfern-inc")
ARC = _lead(1354, "Arc", "arc", "11000046", "archq")

SAM = _author(
    2820,
    "sam hadley",
    "ceo @ Trailpup - GPS collars for curious dogs",
    "https://www.linkedin.com/in/sam-hadley-a1b2c3d4?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample1",
)
RAVI = _author(
    2714,
    "Ravi Menon",
    "Founder/CEO Tagwise Inc. | Finder tags that last a year | TagLinkᵀᴹ",
    "https://www.linkedin.com/in/kmenon?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample2",
)
VICTOR = _author(
    2718,
    "Victor Arden",
    "CRO @ QBX | Helping Brands Launch & Scale | Crowdfunding & eCommerce Expert | Advisor | "
    "Kickstarter/Indiegogo",
    "https://www.linkedin.com/in/victor-arden?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample3",
)
BEN_HOLLIS = _author(
    2718,
    "Ben Hollis",
    "CEO & Founder, Managing Partner & Celebrity Relations at Roamtag",
    "https://www.linkedin.com/in/ben-hollis-5e6f7a8b?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample4",
    role="original_poster",
)
ANNE_MARIE = _author(
    2720,
    "Anne-Marie Dubois",
    "Founder & CEO, New Fern Technologies | Roamly is a clip-on GPS tag that turns any collar into a studio",
    "https://www.linkedin.com/in/jpdubois?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample5",
)
SINGALO = _author(
    2720,
    "Singalo Group",
    "2,244 followers",
    "https://www.linkedin.com/company/singalo-group/posts",
    company=True,
    role="original_poster",
)
HARBOR_PAGE = _author(
    2784, "Harbor&Pine", None, "https://www.linkedin.com/company/harbor&pine/posts", company=True
)
DEVICEWEEKLY = _author(
    2789, "Device Weekly", None, "https://www.linkedin.com/company/deviceweekly/posts", company=True
)
MARA = _author(
    2801,
    "Mara Quint",
    "Executive Director of Content, The Beacon Awards",
    "https://www.linkedin.com/in/maraquint?miniProfileUrn=urn%3Ali%3Afsd_profile%3AACoAAAexample6",
)


def _kind(lead, author):
    return classify_author(lead, author, common_words=COMMON, max_short_length=3)


@pytest.mark.parametrize(
    ("case", "lead", "author", "expected"),
    [
        ("P1 the company's own page", HARBOR, HARBOR_PAGE, AuthorKind.OWN_PAGE),
        ("P2 another organisation's page", PETLUME, DEVICEWEEKLY, AuthorKind.OTHER_PAGE),
        ("P3 headline names the company, headline channel", TAGWISE, RAVI, AuthorKind.NAMED_IN_HEADLINE),
        ("P4 headline names the company, mentioned channel", TRAILPUP, SAM, AuthorKind.NAMED_IN_HEADLINE),
        ("P5 headline does not name the company", ROAMTAG, VICTOR, AuthorKind.NOT_NAMED),
        ("P6 the reposter", NEW_FERN, ANNE_MARIE, AuthorKind.NAMED_IN_HEADLINE),
        ("P6 original author is another organisation's page", NEW_FERN, SINGALO, AuthorKind.OTHER_PAGE),
        ("P6 original author is this company's founder", ROAMTAG, BEN_HOLLIS, AuthorKind.NAMED_IN_HEADLINE),
        ("P7 only part of the name matches", QBX_NORDIC, VICTOR, AuthorKind.PARTIAL_NAME),
        ("P8 the name is a common word", ARC, MARA, AuthorKind.NAME_TOO_COMMON),
    ],
)
def test_every_case_from_the_design_with_real_rows(case, lead, author, expected):
    assert _kind(lead, author) is expected, case


def test_roamtag_repost_splits_into_a_third_party_and_the_founder():
    assert (_kind(ROAMTAG, VICTOR), _kind(ROAMTAG, BEN_HOLLIS)) == (
        AuthorKind.NOT_NAMED,
        AuthorKind.NAMED_IN_HEADLINE,
    )


def test_a_name_only_matches_as_a_whole_word():
    fake = _author(1, "x", "Head of trailpupic content", "https://www.linkedin.com/in/x")
    assert _kind(TRAILPUP, fake) is AuthorKind.NOT_NAMED


def test_a_company_page_of_a_name_only_lead_is_compared_by_name():
    page = _author(1, "Tagwise Inc.", None, "https://www.linkedin.com/company/tagwise/posts", company=True)
    assert _kind(TAGWISE, page) is AuthorKind.OWN_PAGE


@pytest.mark.parametrize(
    ("name", "expected"),
    [("air", True), ("bbc", True), ("fever", True), ("trailpup", False), ("qbx nordic", False)],
)
def test_name_too_common(name, expected):
    assert name_too_common(name, common_words=COMMON, max_short_length=3) is expected


SAM_JOB = CurrentJob(
    company_name="Trailpup",
    position="Founder",
    company_id="11000008",
    company_slug="trailpup",
    company_linkedin_url="https://www.linkedin.com/company/trailpup/",
)
RAVI_JOB = CurrentJob(
    company_name="Tagwise Inc.",
    position="Founder and CEO",
    company_id=None,
    company_slug=None,
    company_linkedin_url=None,
)


def test_real_jobs_match_by_id_and_by_name():
    assert job_matches_lead(TRAILPUP, SAM_JOB) is True
    assert job_matches_lead(TAGWISE, RAVI_JOB) is True


def test_when_both_sides_have_an_id_a_same_name_does_not_rescue_it():
    namesake = CurrentJob(
        company_name="Trailpup",
        position=None,
        company_id="99999999",
        company_slug="trailpup-llc",
        company_linkedin_url=None,
    )
    assert job_matches_lead(TRAILPUP, namesake) is False


def test_p9_he_left_so_the_lookup_does_not_match():
    spotify = CurrentJob(
        company_name="Spotify",
        position=None,
        company_id="200001",
        company_slug="spotify",
        company_linkedin_url="https://www.linkedin.com/company/spotify/",
    )
    assert pick_current_job(TRAILPUP, (spotify,)) == (spotify, False)


def test_the_matching_job_is_picked_even_when_it_is_not_first():
    other = CurrentJob(
        company_name="Some Advisory",
        position=None,
        company_id="1",
        company_slug="adv",
        company_linkedin_url=None,
    )
    assert pick_current_job(TRAILPUP, (other, SAM_JOB)) == (SAM_JOB, True)
    assert pick_current_job(TRAILPUP, ()) == (None, False)
