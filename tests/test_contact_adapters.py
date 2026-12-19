from __future__ import annotations

import json
import pathlib
from decimal import Decimal

import httpx
import pytest

from adapters import apify, harvestapi_company, harvestapi_profile, website
from models import ContactSource, CurrentJob, FoundContact

PROBE = pathlib.Path(__file__).resolve().parent / "fixtures" / "contacts"


def _probe(name: str) -> list[dict]:
    return json.loads((PROBE / f"{name}.json").read_text(encoding="utf-8"))


def test_trailpup_company_details_translate_to_a_profile():
    item = _probe("company_trailpup")[0]

    profile = harvestapi_company.to_profile(item)

    assert harvestapi_company.item_company_id(item) == "11000008"
    assert profile.website == "http://www.trailpup.com"
    assert (profile.employee_count, profile.employee_count_range) == (11, "2-10")
    assert profile.founded_year == 2022
    assert profile.location == "United States"
    assert profile.industries == ("Consumer Electronics",)
    assert profile.phone is None
    assert profile.raw is item


def test_two_more_companies_translate_without_errors():
    items = {harvestapi_company.item_company_id(i): i for i in _probe("company_trekfin_kova")}

    assert harvestapi_company.to_profile(items["96000007"]).website == "https://trekfin.com/"
    assert harvestapi_company.to_profile(items["9000009"]).website == "http://kovabrand.com"


def test_missing_or_bad_company_fields_become_none_not_errors():
    profile = harvestapi_company.to_profile(
        {"id": "1", "website": "", "employeeCount": -3, "foundedOn": {"year": 12}, "locations": []}
    )

    assert (profile.website, profile.employee_count, profile.founded_year) == (None, None, None)
    assert (profile.location, profile.employee_count_range, profile.industries) == (None, None, ())


def test_the_top_size_band_has_no_upper_bound():
    profile = harvestapi_company.to_profile({"id": "1", "employeeCountRange": {"start": 10001, "end": None}})
    assert profile.employee_count_range == "10001+"


def test_fetch_companies_sends_numeric_id_urls(monkeypatch):
    sent = []
    monkeypatch.setattr(apify, "run_actor", lambda actor, body, **kw: sent.append((actor, body)) or [])

    assert harvestapi_company.fetch_companies([]).cost_usd == Decimal("0")
    harvestapi_company.fetch_companies(["11000008", "96000007"])

    assert sent == [
        (
            "harvestapi~linkedin-company",
            {
                "companies": [
                    "https://www.linkedin.com/company/11000008/",
                    "https://www.linkedin.com/company/96000007/",
                ]
            },
        )
    ]


def test_a_profile_url_from_our_signals_is_cleaned_to_one_key():
    ours = (
        "https://www.linkedin.com/in/sam-hadley-a1b2c3d4?miniProfileUrn="
        "urn%3Ali%3Afsd_profile%3AACoAAAexample0000000000000000000000000001"
    )
    theirs = _probe("profile_sam_hadley")[0]["linkedinUrl"]

    assert harvestapi_profile.clean_profile_url(ours) == theirs
    assert harvestapi_profile.clean_profile_url(theirs + "/") == theirs
    assert harvestapi_profile.clean_profile_url("https://WWW.LinkedIn.com/in/kmenon/") == (
        "https://www.linkedin.com/in/kmenon"
    )


def test_sam_hadley_translates_with_his_job_and_his_risky_email():
    item = _probe("profile_sam_hadley")[0]

    person = harvestapi_profile.to_person(item)

    assert harvestapi_profile.item_request_url(item) == "https://www.linkedin.com/in/sam-hadley-a1b2c3d4"
    assert person.name == "sam hadley"
    assert person.current_jobs == (
        CurrentJob(
            company_name="Trailpup",
            position="Founder",
            company_id="11000008",
            company_slug="trailpup",
            company_linkedin_url="https://www.linkedin.com/company/trailpup/",
        ),
    )
    assert person.emails == (
        FoundContact(
            channel=person.emails[0].channel,
            value="sam@trailpup.com",
            source=ContactSource.LINKEDIN_EMAIL_SEARCH,
            source_url="https://www.linkedin.com/in/sam-hadley-a1b2c3d4",
            email_status="risky",
            catch_all=True,
            found_in_google=True,
            quality_score=75,
        ),
    )
    assert person.company_websites == ("trailpup.com",)


def test_ravi_menon_has_no_email_and_a_company_without_a_page():
    person = harvestapi_profile.to_person(_probe("profile_ravi_menon")[0])

    assert person.emails == ()
    assert person.company_websites == ()
    assert person.current_jobs == (
        CurrentJob(
            company_name="Tagwise Inc.",
            position="Founder and CEO",
            company_id=None,
            company_slug=None,
            company_linkedin_url=None,
        ),
    )


def test_a_second_job_that_is_still_going_counts_as_current():
    rawgrain = {
        "companyName": "Rawgrain",
        "position": "Partner",
        "companyId": "112000008",
        "companyUniversalName": "rawgraincreative",
        "companyLinkedinUrl": "https://www.linkedin.com/company/rawgraincreative/",
        "endDate": {"text": "Present"},
    }
    item = {
        "linkedinUrl": "https://www.linkedin.com/in/owenpark",
        "originalQuery": {"url": "https://www.linkedin.com/in/owenpark"},
        "currentPosition": [rawgrain],
        "experience": [
            rawgrain,
            {
                "companyName": "Solenē",
                "position": "Co-Founder",
                "companyId": "9336771",
                "companyUniversalName": "solenē-llc",
                "companyLinkedinUrl": "https://www.linkedin.com/company/solen%C4%93-llc/",
                "endDate": {"text": "Present"},
            },
            {
                "companyName": "Federal Reserve Bank of New York",
                "position": "Analyst, Capital Markets",
                "companyId": "2788",
                "endDate": {"text": "Jul 2018", "year": 2018, "month": "Jul"},
            },
        ],
    }

    person = harvestapi_profile.to_person(item)

    assert [(job.company_name, job.position) for job in person.current_jobs] == [
        ("Rawgrain", "Partner"),
        ("Solenē", "Co-Founder"),
    ]


def test_a_quality_score_out_of_range_becomes_none():
    item = {
        "linkedinUrl": "https://www.linkedin.com/in/x",
        "originalQuery": {"url": "https://www.linkedin.com/in/x"},
        "emails": [{"email": "x@y.com", "qualityScore": 140}, {"email": ""}],
    }

    person = harvestapi_profile.to_person(item)

    assert [(e.value, e.quality_score) for e in person.emails] == [("x@y.com", None)]


def test_fetch_profiles_asks_for_email_search_with_the_exact_mode_text(monkeypatch):
    sent = []
    monkeypatch.setattr(apify, "run_actor", lambda actor, body, **kw: sent.append((actor, body)) or [])

    harvestapi_profile.fetch_profiles(["https://www.linkedin.com/in/kmenon"])

    actor, body = sent[0]
    assert actor == "harvestapi~linkedin-profile-scraper"
    assert body["profileScraperMode"] == "Profile details + email search ($10 per 1k)"
    assert body["urls"] == ["https://www.linkedin.com/in/kmenon"]


def test_trailpup_homepage_gives_its_contact_email():
    page = (PROBE / "homepage_www.trailpup.com.html").read_text(encoding="utf-8")

    assert website.extract_emails(page, "https://home.trailpup.com") == ("contact@trailpup.com",)


def test_kova_email_only_counts_against_the_site_it_redirected_to():
    page = (PROBE / "homepage_www.kovabrand.com.html").read_text(encoding="utf-8")

    assert website.extract_emails(page, "https://kovatrackers.com") == ("mark@kovatrackers.com",)
    assert website.extract_emails(page, "http://www.kovabrand.com") == ()


def test_emails_from_other_sites_and_image_names_are_dropped():
    page = """
        <a href="mailto:Hello@Trailpup.com">Hello@Trailpup.com</a>
        <img src="logo@2x.png"> <footer>built by hi@wix.com</footer>
        <a href="mailto:%20press@trailpup.com">press</a> support&#64;trailpup.com.
        <p>hello@trailpup.com</p>
    """

    got = website.extract_emails(page, "https://home.trailpup.com")

    assert got == ("Hello@Trailpup.com", "press@trailpup.com", "support@trailpup.com")


def test_cloudflare_hidden_emails_are_decoded():
    page = (
        '<a href="/cdn-cgi/l/email-protection#9df5f8f1f1f2ddf8e5fcf0edf1f8b3fef2f0">'
        "[email&#160;protected]</a>"
    )

    assert website.extract_emails(page, "https://www.example.com") == ("hello@example.com",)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("https://home.trailpup.com/about", "trailpup.com"),
        ("mail.trailpup.com", "trailpup.com"),
        ("www.example.co.uk", "example.co.uk"),
        ("shop.brand.com.cn", "brand.com.cn"),
        ("localhost", "localhost"),
    ],
)
def test_registrable_domain(given, expected):
    assert website.registrable_domain(given) == expected


def test_fetch_homepage_follows_redirects_and_reports_the_final_url(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs["follow_redirects"]))
        request = httpx.Request("GET", "https://home.trailpup.com")
        return httpx.Response(200, text="<p>contact@trailpup.com</p>", request=request)

    monkeypatch.setattr(website.httpx, "get", fake_get)

    page = website.fetch_homepage("trailpup.com")

    assert calls == [("http://trailpup.com", True)]
    assert (page.final_url, page.error) == ("https://home.trailpup.com", None)
    assert "contact@trailpup.com" in page.html


def test_fetch_homepage_never_raises(monkeypatch):

    def refused(url, **kwargs):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(website.httpx, "get", refused)
    assert website.fetch_homepage("http://x.com").error == "ConnectTimeout"

    def forbidden(url, **kwargs):
        return httpx.Response(403, request=httpx.Request("GET", "https://x.com/"))

    monkeypatch.setattr(website.httpx, "get", forbidden)
    page = website.fetch_homepage("http://x.com")
    assert (page.error, page.html, page.final_url) == ("HTTP 403", None, "https://x.com/")


def test_the_conftest_gate_blocks_real_actor_calls():
    with pytest.raises(RuntimeError, match="allow_real_web"):
        harvestapi_company.fetch_companies(["11000008"])
    with pytest.raises(RuntimeError, match="allow_real_web"):
        website.fetch_homepage("http://www.trailpup.com")
