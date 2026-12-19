from __future__ import annotations

import datetime as dt
import json
import pathlib
from decimal import Decimal

import pytest

from adapters import apify, harvestapi_company, harvestapi_profile, website
from discovery.authorship import classify_author
from models import (
    NO_CONTACTS,
    AuthorKind,
    AuthorRef,
    CardRelation,
    CompanyProfile,
    ContactChannel,
    ContactSource,
    DomainWrite,
    FoundContact,
    LeadForContacts,
    PersonLookup,
    SavedContact,
    SavedPersonLookup,
)
from persistence import contacts_db
from triggers import contacts
from triggers.interactive_discovery.budget import MonthlyCapReached

PROBE = pathlib.Path(__file__).resolve().parent / "fixtures" / "contacts"
NOW = dt.datetime(2026, 9, 27, 18, tzinfo=dt.UTC)
CONFIG = contacts.load_contacts_config()


def _probe(name):
    return json.loads((PROBE / f"{name}.json").read_text(encoding="utf-8"))


def _lead(lead_id, display, normalized, company_id, slug):
    return LeadForContacts(
        lead_id, display, normalized, "li_id" if company_id else "name", company_id, slug, None
    )


def _author(signal_id, name, headline, url, *, company=False):
    return AuthorRef(
        signal_id, "poster", name, headline, url, company, "https://www.linkedin.com/posts/x", NOW
    )


TRAILPUP = _lead(1388, "Trailpup", "trailpup", "11000008", "trailpup")
TAGWISE = _lead(1281, "Tagwise Inc.", "tagwise", None, None)
PETLUME = _lead(1341, "Petlume", "petlume", "18000001", "petlumetrackers")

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
DEVICEWEEKLY = _author(
    2789, "Device Weekly", None, "https://www.linkedin.com/company/deviceweekly/posts", company=True
)

SAM_URL = "https://www.linkedin.com/in/sam-hadley-a1b2c3d4"
RAVI_URL = "https://www.linkedin.com/in/kmenon"

INPUTS = {
    1388: (TRAILPUP, [SAM]),
    1281: (TAGWISE, [RAVI]),
    1341: (PETLUME, [DEVICEWEEKLY]),
}


def _saved_lookup(url):
    lookup = PersonLookup(url, "x", None, None, None, True, {})
    return SavedPersonLookup(id=1, signal_id=None, lookup=lookup, fetched_at=NOW)


def test_the_plan_for_trailpup_tagwise_petlume():
    plan = contacts.plan_lookups(INPUTS, profiles={}, lookups={}, config=CONFIG)

    assert plan.companies == {"11000008": 1388, "18000001": 1341}
    assert set(plan.people) == {SAM_URL, RAVI_URL}
    assert plan.people[SAM_URL] == [(1388, SAM)]


def test_a_company_fetched_before_is_not_fetched_again():
    profile = CompanyProfile(None, None, None, None, None, (), None, {})
    plan = contacts.plan_lookups(INPUTS, profiles={1388: profile}, lookups={}, config=CONFIG)
    assert "11000008" not in plan.companies


def test_people_looked_up_before_count_toward_the_two_per_company():
    another = _author(9, "Other Founder", "Co-founder at Trailpup", "https://www.linkedin.com/in/other")
    third = _author(10, "Third", "Trailpup engineer", "https://www.linkedin.com/in/third")
    inputs = {1388: (TRAILPUP, [SAM, SAM, another, third])}

    fresh = contacts.plan_lookups(inputs, profiles={}, lookups={}, config=CONFIG)
    assert set(fresh.people) == {SAM_URL, "https://www.linkedin.com/in/other"}

    one_done = contacts.plan_lookups(
        inputs, profiles={}, lookups={1388: [_saved_lookup(SAM_URL)]}, config=CONFIG
    )
    assert set(one_done.people) == {"https://www.linkedin.com/in/other"}

    two_done = contacts.plan_lookups(
        inputs,
        profiles={},
        lookups={1388: [_saved_lookup(SAM_URL), _saved_lookup("https://www.linkedin.com/in/zzz")]},
        config=CONFIG,
    )
    assert two_done.people == {}


def test_one_person_in_two_companies_is_paid_for_once():
    both = _author(11, "Pat", "Founder, Trailpup | Advisor, Tagwise", "https://www.linkedin.com/in/pat")
    plan = contacts.plan_lookups(
        {1388: (TRAILPUP, [both]), 1281: (TAGWISE, [both])}, profiles={}, lookups={}, config=CONFIG
    )
    assert list(plan.people) == ["https://www.linkedin.com/in/pat"]
    assert [lead_id for lead_id, _ in plan.people["https://www.linkedin.com/in/pat"]] == [1388, 1281]


def test_quote():
    plan = contacts.plan_lookups(INPUTS, profiles={}, lookups={}, config=CONFIG)
    assert contacts.quote_usd(plan, CONFIG) == Decimal("0.02805")
    assert contacts.quote_usd(contacts.LookupPlan(companies={}, people={}), CONFIG) == Decimal("0")


def test_the_real_config_file_loads():
    assert CONFIG.max_people_per_lead == 2
    assert CONFIG.person_with_email_usd == Decimal("0.01")
    assert "air" in CONFIG.common_words


def test_a_generic_word_in_the_company_name_does_not_count_as_a_partial_match():
    kite = _lead(1527, "Kite Creative Group", "kite creative group", None, "kite-creative-group")
    james = _author(
        3100,
        "James Whitlow",
        "Creative Director at Paper Moon Lab",
        "https://www.linkedin.com/in/jameswhitlow",
    )

    kind = classify_author(
        kite, james, common_words=CONFIG.common_words, max_short_length=CONFIG.max_short_length
    )

    assert kind is AuthorKind.NOT_NAMED


class FakeConn:
    def __init__(self, log):
        self.log = log

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def commit(self):
        self.log.append(("commit",))

    def rollback(self):
        self.log.append(("rollback",))


@pytest.fixture
def world(monkeypatch):
    env = {
        "inputs": dict(INPUTS),
        "profiles": {},
        "lookups": {},
        "existing": {},
        "company_cost": Decimal("0.00805"),
        "people_cost": Decimal("0.01400"),
        "cap_error": None,
        "homepages": {},
        "domain_result": DomainWrite(outcome="written", other_lead_id=None),
        "log": [],
    }
    log = env["log"]

    monkeypatch.setattr(contacts_db, "contact_inputs", lambda cur, ids: env["inputs"])
    monkeypatch.setattr(contacts_db, "latest_profiles", lambda cur, ids: dict(env["profiles"]))
    monkeypatch.setattr(contacts_db, "person_lookups_for", lambda cur, ids: env["lookups"])
    monkeypatch.setattr(contacts_db, "contacts_for", lambda cur, ids: env["existing"])

    def record_spend(cur, **kw):
        log.append(("spend", kw["actor"], kw["cost_usd"], kw["item_count"]))

    def insert_company_profile(cur, lead_id, profile, **kw):
        log.append(("profile", lead_id, profile.website))
        return 1

    def insert_person_lookup(cur, lead_id, lookup, **kw):
        log.append(("lookup", lead_id, lookup.person_linkedin_url, lookup.matches_lead))
        return 7, True

    def insert_contact(cur, lead_id, contact, **kw):
        log.append(("contact", lead_id, contact.value, str(contact.source), kw["person_lookup_id"]))
        return True

    def set_domain(cur, lead_id, domain):
        log.append(("domain", lead_id, domain))
        return env["domain_result"]

    monkeypatch.setattr(contacts_db, "record_spend", record_spend)
    monkeypatch.setattr(contacts_db, "insert_company_profile", insert_company_profile)
    monkeypatch.setattr(contacts_db, "insert_person_lookup", insert_person_lookup)
    monkeypatch.setattr(contacts_db, "insert_contact", insert_contact)
    monkeypatch.setattr(contacts_db, "set_domain_if_empty", set_domain)

    def fetch_companies(ids):
        log.append(("fetch_companies", sorted(ids)))
        items = [i for i in _probe("company_trailpup") if i["id"] in ids]
        return apify.ActorRun(items=items, cost_usd=env["company_cost"], charged_events={})

    def fetch_profiles(urls):
        log.append(("fetch_profiles", sorted(urls)))
        items = [*_probe("profile_sam_hadley"), *_probe("profile_ravi_menon")]
        items = [i for i in items if harvestapi_profile.item_request_url(i) in urls]
        return apify.ActorRun(items=items, cost_usd=env["people_cost"], charged_events={})

    monkeypatch.setattr(harvestapi_company, "fetch_companies", fetch_companies)
    monkeypatch.setattr(harvestapi_profile, "fetch_profiles", fetch_profiles)

    trailpup_html = (PROBE / "homepage_www.trailpup.com.html").read_text(encoding="utf-8")
    env["homepages"]["http://www.trailpup.com"] = website.Homepage(
        "http://www.trailpup.com", "https://home.trailpup.com", trailpup_html, None
    )

    def fetch_homepage(url):
        log.append(("homepage", url))
        return env["homepages"].get(url, website.Homepage(url, None, None, "ConnectTimeout"))

    monkeypatch.setattr(website, "fetch_homepage", fetch_homepage)

    def check_cap(cur, **kw):
        log.append(("cap", Decimal(str(kw["estimate_usd"]))))
        if env["cap_error"]:
            raise env["cap_error"]
        return 0.5

    monkeypatch.setattr(contacts, "check_monthly_cap", check_cap)
    return env


def _run(env):
    return contacts.find_contacts(FakeConn(env["log"]), [1388, 1281, 1341], run_id=45, now=NOW)


def test_the_whole_flow_for_trailpup_tagwise_petlume(world):
    report = _run(world)
    log = world["log"]

    steps = [entry[0] for entry in log]
    assert steps == [
        "cap",
        "fetch_companies",
        "spend",
        "commit",
        "profile",
        "commit",
        "fetch_profiles",
        "spend",
        "commit",
        "lookup",
        "contact",
        "lookup",
        "commit",
        "homepage",
        "contact",
        "domain",
        "commit",
    ]

    assert ("cap", Decimal("0.02805")) in log
    assert ("spend", "harvestapi/linkedin-company", Decimal("0.00805"), 1) in log
    assert ("spend", "harvestapi/linkedin-profile-scraper", Decimal("0.01400"), 2) in log
    assert ("lookup", 1388, SAM_URL, True) in log
    assert ("contact", 1388, "sam@trailpup.com", "linkedin_email_search", 7) in log
    assert ("lookup", 1281, RAVI_URL, True) in log
    assert ("contact", 1388, "contact@trailpup.com", "website", None) in log
    assert ("domain", 1388, "trailpup.com") in log

    assert report.spent_usd == Decimal("0.02205")
    assert report.changed_emails == {}
    assert (report.companies_fetched, report.people_looked_up, report.people_matched) == (1, 2, 2)
    assert (report.emails_from_people, report.emails_from_websites) == (1, 1)
    assert report.missing == {"18000001": 1341}


def test_p9_a_person_who_left_gets_a_lookup_row_but_no_email(world):
    other = _lead(1388, "Trailpup", "trailpup", "55555555", "trailpup-other")
    world["inputs"] = {1388: (other, [SAM])}

    report = _run(world)

    assert ("lookup", 1388, SAM_URL, False) in world["log"]
    assert not any(e[0] == "contact" and e[2] == "sam@trailpup.com" for e in world["log"])
    assert (report.people_looked_up, report.people_matched, report.emails_from_people) == (1, 0, 0)


def test_over_the_cap_spends_nothing_but_still_reads_known_homepages(world):
    world["cap_error"] = MonthlyCapReached(
        spent_usd=9.99,
        estimate_usd=0.03,
        cap_usd=10.0,
        since=dt.datetime(2026, 9, 21, tzinfo=dt.UTC),
        resets_at=dt.datetime(2026, 10, 21, tzinfo=dt.UTC),
    )
    world["profiles"] = {
        1388: CompanyProfile(
            "http://www.trailpup.com", 11, "2-10", 2022, "United States", ("Consumer Electronics",), None, {}
        )
    }

    report = _run(world)
    steps = [e[0] for e in world["log"]]

    assert "fetch_companies" not in steps and "fetch_profiles" not in steps and "spend" not in steps
    assert "cap" in report.blocked_by_cap
    assert report.spent_usd == Decimal("0")
    assert ("homepage", "http://www.trailpup.com") in world["log"]


def test_missing_charge_from_apify_is_booked_at_list_price(world):
    world["company_cost"] = None

    _run(world)

    assert ("spend", "harvestapi/linkedin-company", Decimal("0.00805"), 1) in world["log"]


def test_a_homepage_already_mined_is_not_fetched_again(world):
    found = FoundContact(
        "email",
        "contact@trailpup.com",
        ContactSource.WEBSITE,
        "https://home.trailpup.com",
        None,
        None,
        None,
        None,
    )
    world["existing"] = {1388: [SavedContact(id=12, contact=found, person_lookup_id=None, found_at=NOW)]}

    _run(world)

    assert not any(e[0] == "homepage" for e in world["log"])


def test_a_broken_homepage_and_a_taken_domain_are_reported(world):
    world["homepages"]["http://www.trailpup.com"] = website.Homepage(
        "http://www.trailpup.com", None, None, "ConnectTimeout"
    )
    report = _run(world)
    assert report.homepage_errors == {1388: "ConnectTimeout"}

    world["log"].clear()
    trailpup_html = (PROBE / "homepage_www.trailpup.com.html").read_text(encoding="utf-8")
    world["homepages"]["http://www.trailpup.com"] = website.Homepage(
        "http://www.trailpup.com", "https://home.trailpup.com", trailpup_html, None
    )
    world["domain_result"] = DomainWrite(outcome="taken", other_lead_id=1288)
    report = _run(world)
    assert report.domain_conflicts == {1388: 1288}


def test_nothing_to_do_does_not_touch_the_cap_or_the_actors(world):
    world["inputs"] = {1341: (PETLUME, [DEVICEWEEKLY])}
    world["profiles"] = {1341: CompanyProfile(None, None, None, None, None, (), None, {})}

    report = _run(world)

    assert [e[0] for e in world["log"]] == []
    assert report.spent_usd == Decimal("0")


def _website_email(value):
    found = FoundContact(
        ContactChannel.EMAIL,
        value,
        ContactSource.WEBSITE,
        "https://home.trailpup.com",
        None,
        None,
        None,
        None,
    )
    return SavedContact(id=12, contact=found, person_lookup_id=None, found_at=NOW)


def test_a_new_address_for_a_lead_that_already_had_one_is_reported(world):
    world["inputs"] = {1388: (TRAILPUP, [SAM])}
    world["existing"] = {1388: [_website_email("contact@trailpup.com")]}

    report = _run(world)

    assert ("contact", 1388, "sam@trailpup.com", "linkedin_email_search", 7) in world["log"]
    assert report.changed_emails == {1388: (["sam@trailpup.com"], ["contact@trailpup.com"])}


def test_the_same_address_from_another_source_is_not_a_change(world):
    world["inputs"] = {1388: (TRAILPUP, [SAM])}
    world["existing"] = {1388: [_website_email("SAM@trailpup.com")]}

    report = _run(world)

    assert report.changed_emails == {}


def test_an_actor_failure_skips_that_step_but_the_rest_still_runs(world, monkeypatch):

    def failing(ids):
        raise RuntimeError("run abc ended with status FAILED")

    monkeypatch.setattr(harvestapi_company, "fetch_companies", failing)
    world["profiles"] = {
        1388: CompanyProfile(
            "http://www.trailpup.com", 11, "2-10", 2022, "United States", ("Consumer Electronics",), None, {}
        )
    }

    report = _run(world)
    steps = [e[0] for e in world["log"]]

    assert report.actor_errors == {"company_profile": "RuntimeError: run abc ended with status FAILED"}
    assert "rollback" in steps
    assert "fetch_profiles" in steps
    assert ("homepage", "http://www.trailpup.com") in world["log"]


def test_a_website_on_a_shared_platform_is_not_taken_as_the_company_domain(world):
    world["inputs"] = {1388: (TRAILPUP, [])}
    world["homepages"]["http://www.trailpup.com"] = website.Homepage(
        "http://www.trailpup.com",
        "https://linktr.ee/trailpup",
        "<a href='mailto:help@linktr.ee'>help</a>",
        None,
    )

    report = _run(world)

    assert report.shared_hosts == {1388: "linktr.ee"}
    assert not any(e[0] in ("contact", "domain") for e in world["log"])


def _saved_sam(matches=True, company="Trailpup"):
    lookup = PersonLookup(
        person_linkedin_url=SAM_URL,
        person_name="sam hadley",
        headline="ceo @ Trailpup - GPS collars for curious dogs",
        current_company_name=company,
        current_company_linkedin_url="https://www.linkedin.com/company/trailpup/",
        matches_lead=matches,
        raw=_probe("profile_sam_hadley")[0],
    )
    return SavedPersonLookup(id=7, signal_id=2820, lookup=lookup, fetched_at=NOW)


def _card_world(monkeypatch, *, inputs, profiles=None, lookups=None, saved=None):
    monkeypatch.setattr(contacts_db, "contact_inputs", lambda cur, ids: inputs)
    monkeypatch.setattr(contacts_db, "latest_profiles", lambda cur, ids: profiles or {})
    monkeypatch.setattr(contacts_db, "person_lookups_for", lambda cur, ids: lookups or {})
    monkeypatch.setattr(contacts_db, "contacts_for", lambda cur, ids: saved or {})


def test_card_contacts_for_trailpup_after_one_round(monkeypatch):
    trailpup = LeadForContacts(1388, "Trailpup", "trailpup", "li_id", "11000008", "trailpup", "trailpup.com")
    website_email = _website_email("contact@trailpup.com")
    sam_email = SavedContact(
        id=13,
        contact=FoundContact(
            ContactChannel.EMAIL,
            "sam@trailpup.com",
            ContactSource.LINKEDIN_EMAIL_SEARCH,
            SAM_URL,
            "risky",
            True,
            True,
            75,
        ),
        person_lookup_id=7,
        found_at=NOW,
    )
    profile = CompanyProfile(
        "http://www.trailpup.com", 11, "2-10", 2022, "United States", ("Consumer Electronics",), None, {}
    )
    _card_world(
        monkeypatch,
        inputs={1388: (trailpup, [SAM, SAM])},
        profiles={1388: profile},
        lookups={1388: [_saved_sam()]},
        saved={1388: [sam_email, website_email]},
    )

    got = contacts.card_contacts(object(), [1388])[1388]

    assert got.website_url == "https://trailpup.com"
    assert got.company_page_url == "https://www.linkedin.com/company/trailpup/"
    assert got.profile == profile
    assert [(e.value, e.person_name) for e in got.emails] == [
        ("sam@trailpup.com", "sam hadley"),
        ("contact@trailpup.com", None),
    ]
    assert [(p.name, p.relation, p.position) for p in got.people] == [
        ("sam hadley", CardRelation.MEMBER, "Founder")
    ]
    assert got.people[0].profile_url == SAM_URL


def test_card_contacts_relations_before_and_after_looking_up(monkeypatch):
    _card_world(monkeypatch, inputs={1388: (TRAILPUP, [SAM])})
    assert contacts.card_contacts(object(), [1388])[1388].people[0].relation is CardRelation.NOT_LOOKED_UP

    _card_world(monkeypatch, inputs={1388: (TRAILPUP, [SAM])}, lookups={1388: [_saved_sam(False, "Spotify")]})
    left = contacts.card_contacts(object(), [1388])[1388].people[0]
    assert (left.relation, left.current_company) == (CardRelation.LEFT, "Spotify")

    _card_world(monkeypatch, inputs={1341: (PETLUME, [DEVICEWEEKLY])})
    page = contacts.card_contacts(object(), [1341])[1341]
    assert page.people[0].relation is CardRelation.OTHER_PAGE
    assert page.emails == () and page.profile is None
    assert page.people[0].profile_url == "https://www.linkedin.com/company/deviceweekly/"


def _saved_owen():
    rawgrain = {
        "companyName": "Rawgrain",
        "position": "Partner",
        "companyId": "112000008",
        "companyUniversalName": "rawgraincreative",
        "companyLinkedinUrl": "https://www.linkedin.com/company/rawgraincreative/",
        "company": {"name": "Rawgrain", "website": "https://rawgraincreative.com/"},
        "endDate": {"text": "Present"},
    }
    solene = {
        "companyName": "Solenē",
        "position": "Co-Founder",
        "companyId": "9336771",
        "companyUniversalName": "solenē-llc",
        "companyLinkedinUrl": "https://www.linkedin.com/company/solen%C4%93-llc/",
        "endDate": {"text": "Present"},
    }
    raw = {
        "linkedinUrl": "https://www.linkedin.com/in/owenpark",
        "originalQuery": {"url": "https://www.linkedin.com/in/owenpark"},
        "currentPosition": [rawgrain],
        "experience": [rawgrain, solene],
    }
    lookup = PersonLookup(
        person_linkedin_url="https://www.linkedin.com/in/owenpark",
        person_name="Owen Park",
        headline="Co-Founder @ Solenē",
        current_company_name="Solenē",
        current_company_linkedin_url="https://www.linkedin.com/company/solen%C4%93-llc/",
        matches_lead=True,
        raw=raw,
    )
    return SavedPersonLookup(id=5, signal_id=3000, lookup=lookup, fetched_at=NOW)


def test_an_email_on_his_other_jobs_domain_names_that_company():
    solene = _lead(1518, "Solenē", "solenē", None, None)
    owen = _saved_owen()

    assert contacts._other_company("owen.park@rawgraincreative.com", owen, solene, None) == "Rawgrain"
    assert contacts._other_company("owen@solene.co", owen, solene, "solene.co") is None
    assert contacts._other_company("owen@gmail.com", owen, solene, None) is None
    assert contacts._other_company("info@rawgraincreative.com", None, solene, None) is None


def test_card_contacts_for_a_lead_not_in_the_database_is_empty(monkeypatch):
    _card_world(monkeypatch, inputs={})
    assert contacts.card_contacts(object(), [9999]) == {9999: NO_CONTACTS}


@pytest.mark.parametrize(("push_below_line", "min_score"), [(True, None), (False, 60)])
def test_the_leads_to_contact_follow_the_push_below_line_switch(monkeypatch, push_below_line, min_score):
    import dataclasses

    from delivery.cards import load_card_config

    config = dataclasses.replace(load_card_config(), push_below_line=push_below_line)
    asked = {}

    def fake_leads(cur, run_id, *, min_score):
        asked["args"] = (run_id, min_score)
        return [1285, 1388]

    def fake_find(conn, lead_ids, *, run_id, now):
        asked["found"] = (list(lead_ids), run_id)
        return contacts.ContactsReport(lead_count=len(lead_ids))

    monkeypatch.setattr(contacts, "load_card_config", lambda: config)
    monkeypatch.setattr(contacts_db, "leads_to_contact", fake_leads)
    monkeypatch.setattr(contacts, "find_contacts", fake_find)

    report = contacts.find_contacts_for_run(FakeConn([]), run_id=45, now=NOW)

    assert asked["args"] == (45, min_score)
    assert asked["found"] == ([1285, 1388], 45)
    assert report.lead_count == 2
