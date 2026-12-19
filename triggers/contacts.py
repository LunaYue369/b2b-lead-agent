"""Contact lookup before cards are pushed: company overview, post authors, homepage emails."""

from __future__ import annotations

import datetime as dt
import pathlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import yaml

from adapters import harvestapi_company, harvestapi_profile, website
from delivery.cards import load_card_config
from discovery.authorship import classify_author, job_matches_lead, pick_current_job
from models import (
    NO_CONTACTS,
    AuthorKind,
    AuthorRef,
    CardContacts,
    CardEmail,
    CardPerson,
    CardRelation,
    CompanyProfile,
    ContactChannel,
    ContactSource,
    LeadForContacts,
    PersonLookup,
    SavedContact,
    SavedPersonLookup,
    SpendPurpose,
    linkedin_company_slug,
)
from persistence import contacts_db
from triggers.interactive_discovery.budget import MonthlyCapReached, check_monthly_cap, load_budget_config
from triggers.interactive_discovery.query.planner import load_planner_config

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "contacts.yaml"

_COMPANY_ACTOR = harvestapi_company.ACTOR_ID.replace("~", "/")
_PROFILE_ACTOR = harvestapi_profile.ACTOR_ID.replace("~", "/")


@dataclass(frozen=True)
class ContactsConfig:
    """config/contacts.yaml, as read."""

    company_usd: Decimal
    company_run_start_usd: Decimal
    person_with_email_usd: Decimal
    max_people_per_lead: int
    max_short_length: int
    common_words: frozenset[str]
    homepage_workers: int
    shared_hosts: frozenset[str]


def load_contacts_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> ContactsConfig:
    """Read config/contacts.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    prices = raw["prices"]
    names = raw["name_match"]

    config = ContactsConfig(
        company_usd=Decimal(str(prices["company_usd"])),
        company_run_start_usd=Decimal(str(prices["company_run_start_usd"])),
        person_with_email_usd=Decimal(str(prices["person_with_email_usd"])),
        max_people_per_lead=int(raw["max_people_per_lead"]),
        max_short_length=int(names["max_short_length"]),
        common_words=frozenset(str(w).strip().lower() for w in names["common_words"]),
        homepage_workers=int(raw["homepage_workers"]),
        shared_hosts=frozenset(str(h).strip().lower() for h in raw["shared_hosts"]),
    )

    if config.max_people_per_lead < 0:
        raise ValueError(f"max_people_per_lead cannot be negative, got {config.max_people_per_lead}")
    if config.homepage_workers < 1:
        raise ValueError(f"homepage_workers must be at least 1, got {config.homepage_workers}")
    return config


@dataclass(frozen=True)
class LookupPlan:
    """What this batch will pay to look up."""

    companies: dict[str, int]
    people: dict[str, list[tuple[int, AuthorRef]]]


def plan_lookups(
    inputs: dict[int, tuple[LeadForContacts, list[AuthorRef]]],
    *,
    profiles: dict[int, CompanyProfile],
    lookups: dict[int, list[SavedPersonLookup]],
    config: ContactsConfig,
) -> LookupPlan:
    """Which companies need an overview and which people need a paid lookup. Pure."""
    companies: dict[str, int] = {}
    people: dict[str, list[tuple[int, AuthorRef]]] = {}

    for lead_id, (lead, authors) in inputs.items():
        if lead.linkedin_company_id and lead_id not in profiles:
            companies[lead.linkedin_company_id] = lead_id

        done = {
            harvestapi_profile.clean_profile_url(s.lookup.person_linkedin_url)
            for s in lookups.get(lead_id, [])
        }

        room = config.max_people_per_lead - len(done)

        for author in authors:
            if room <= 0:
                break
            if author.is_company_page:
                continue
            kind = classify_author(
                lead, author, common_words=config.common_words, max_short_length=config.max_short_length
            )
            if kind is not AuthorKind.NAMED_IN_HEADLINE:
                continue

            key = harvestapi_profile.clean_profile_url(author.url)
            if key in done:
                continue
            done.add(key)
            room -= 1

            people.setdefault(key, []).append((lead_id, author))

    return LookupPlan(companies=companies, people=people)


def quote_usd(plan: LookupPlan, config: ContactsConfig) -> Decimal:
    """Price a plan from the price list, rounding up. Pure."""
    total = Decimal("0")
    if plan.companies:
        total += config.company_usd * len(plan.companies) + config.company_run_start_usd
    total += config.person_with_email_usd * len(plan.people)
    return total


@dataclass
class ContactsReport:
    """The tally of one find_contacts call, for logs and the reply to the user."""

    lead_count: int = 0
    companies_fetched: int = 0
    people_looked_up: int = 0
    people_matched: int = 0
    emails_from_people: int = 0
    emails_from_websites: int = 0
    spent_usd: Decimal = Decimal("0")
    blocked_by_cap: str | None = None
    homepage_errors: dict[int, str] = field(default_factory=dict)
    shared_hosts: dict[int, str] = field(default_factory=dict)
    actor_errors: dict[str, str] = field(default_factory=dict)
    domain_conflicts: dict[int, int] = field(default_factory=dict)
    changed_emails: dict[int, tuple[list[str], list[str]]] = field(default_factory=dict)
    missing: dict[str, int] = field(default_factory=dict)


def find_contacts_for_run(conn: Any, *, run_id: int, now: dt.datetime) -> ContactsReport:
    """Look up contacts for the companies this run will push. Both entry points call this."""
    card_config = load_card_config()
    min_score = None if card_config.push_below_line else card_config.qualified_score

    with conn.cursor() as cur:
        lead_ids = contacts_db.leads_to_contact(cur, run_id, min_score=min_score)
    conn.commit()

    print(f"[contacts] run {run_id}: {len(lead_ids)} leads will get a card: {lead_ids}")
    return find_contacts(conn, lead_ids, run_id=run_id, now=now)


def find_contacts(
    conn: Any, lead_ids: Sequence[int], *, run_id: int | None, now: dt.datetime
) -> ContactsReport:
    """Look up contacts for a batch of companies and store them. Costs money; commits on its own."""
    config = load_contacts_config()
    report = ContactsReport(lead_count=len(set(lead_ids)))
    if not lead_ids:
        return report

    with conn.cursor() as cur:
        inputs = contacts_db.contact_inputs(cur, lead_ids)

        profiles = contacts_db.latest_profiles(cur, list(inputs))

        lookups = contacts_db.person_lookups_for(cur, list(inputs))

        existing = contacts_db.contacts_for(cur, list(inputs))

    emails_before: dict[int, list[str]] = {}
    for lead_id, saved_list in existing.items():
        for saved in saved_list:
            if saved.contact.channel == ContactChannel.EMAIL:
                known = emails_before.setdefault(lead_id, [])
                if saved.contact.value.lower() not in {v.lower() for v in known}:
                    known.append(saved.contact.value)

    plan = plan_lookups(inputs, profiles=profiles, lookups=lookups, config=config)
    quote = quote_usd(plan, config)
    print(
        f"[contacts] {report.lead_count} leads: {len(plan.companies)} company lookups, "
        f"{len(plan.people)} people lookups, quoted ${quote}"
    )

    if quote > 0:
        try:
            with conn.cursor() as cur:
                check_monthly_cap(
                    cur,
                    estimate_usd=float(quote),
                    now=now,
                    budget=load_budget_config(),
                    unit_price_usd=load_planner_config().unit_price_usd,
                )
        except MonthlyCapReached as err:
            report.blocked_by_cap = str(err)
            print(f"[contacts] over the monthly cap, skipping the paid lookups: {err}")

    if report.blocked_by_cap is None:
        if plan.companies:
            try:
                _fetch_companies(
                    conn, plan, profiles=profiles, run_id=run_id, now=now, config=config, report=report
                )
            except Exception as err:
                conn.rollback()
                report.actor_errors["company_profile"] = f"{type(err).__name__}: {err}"
                print(f"[contacts] company lookup failed, skipping it: {type(err).__name__}: {err}")
        if plan.people:
            try:
                _look_up_people(
                    conn,
                    plan,
                    inputs=inputs,
                    emails_before=emails_before,
                    run_id=run_id,
                    now=now,
                    config=config,
                    report=report,
                )
            except Exception as err:
                conn.rollback()
                report.actor_errors["person_email"] = f"{type(err).__name__}: {err}"
                print(f"[contacts] people lookup failed, skipping it: {type(err).__name__}: {err}")

    _read_homepages(
        conn,
        inputs,
        profiles=profiles,
        existing=existing,
        emails_before=emails_before,
        run_id=run_id,
        now=now,
        config=config,
        report=report,
    )

    for lead_id, (new, old) in report.changed_emails.items():
        print(
            f"[contacts] lead={lead_id} already had {', '.join(old)} and now also {', '.join(new)}; "
            "both are kept, please have someone look"
        )

    print(
        f"[contacts] done: {report.companies_fetched} company profiles, {report.people_looked_up} people "
        "looked up "
        f"({report.people_matched} matched), "
        f"emails: {report.emails_from_people} from profiles, {report.emails_from_websites} from websites, "
        f"spent ${report.spent_usd}"
    )
    return report


def _fetch_companies(
    conn: Any,
    plan: LookupPlan,
    *,
    profiles: dict[int, CompanyProfile],
    run_id: int | None,
    now: dt.datetime,
    config: ContactsConfig,
    report: ContactsReport,
) -> None:
    run = harvestapi_company.fetch_companies(list(plan.companies))

    cost = run.cost_usd
    if cost is None:
        cost = config.company_usd * len(plan.companies) + config.company_run_start_usd
        print(f"[contacts] Apify returned no charge for the company lookup, booking the list price ${cost}")

    with conn.cursor() as cur:
        contacts_db.record_spend(
            cur,
            actor=_COMPANY_ACTOR,
            purpose=SpendPurpose.COMPANY_PROFILE,
            item_count=len(run.items),
            cost_usd=cost,
            run_id=run_id,
            lead_id=next(iter(plan.companies.values())) if len(plan.companies) == 1 else None,
            called_at=now,
        )
    conn.commit()
    report.spent_usd += cost

    returned: set[str] = set()
    with conn.cursor() as cur:
        for item in run.items:
            company_id = harvestapi_company.item_company_id(item)
            lead_id = plan.companies.get(company_id)
            if lead_id is None:
                print(
                    f"[contacts] company lookup returned an id that was not requested, id={company_id}, "
                    "skipping"
                )
                continue
            profile = harvestapi_company.to_profile(item)
            contacts_db.insert_company_profile(cur, lead_id, profile, run_id=run_id, fetched_at=now)
            profiles[lead_id] = profile
            returned.add(company_id)
            report.companies_fetched += 1
    conn.commit()

    for company_id, lead_id in plan.companies.items():
        if company_id not in returned:
            report.missing[company_id] = lead_id
            print(f"[contacts] company lookup returned nothing for lead={lead_id} company id={company_id}")


def _look_up_people(
    conn: Any,
    plan: LookupPlan,
    *,
    inputs: dict[int, tuple[LeadForContacts, list[AuthorRef]]],
    emails_before: dict[int, list[str]],
    run_id: int | None,
    now: dt.datetime,
    config: ContactsConfig,
    report: ContactsReport,
) -> None:
    run = harvestapi_profile.fetch_profiles(list(plan.people))

    cost = run.cost_usd
    if cost is None:
        cost = config.person_with_email_usd * len(plan.people)
        print(f"[contacts] Apify returned no charge for the people lookup, booking the list price ${cost}")

    with conn.cursor() as cur:
        only = next(iter(plan.people.values())) if len(plan.people) == 1 else []
        contacts_db.record_spend(
            cur,
            actor=_PROFILE_ACTOR,
            purpose=SpendPurpose.PERSON_EMAIL,
            item_count=len(run.items),
            cost_usd=cost,
            run_id=run_id,
            lead_id=only[0][0] if len(only) == 1 else None,
            called_at=now,
        )
    conn.commit()
    report.spent_usd += cost

    by_url = {harvestapi_profile.item_request_url(item): item for item in run.items}

    with conn.cursor() as cur:
        for url, pairs in plan.people.items():
            item = by_url.get(url)
            if item is None:
                report.missing[url] = pairs[0][0]
                print(f"[contacts] profile lookup returned nothing for {url}")
                continue

            person = harvestapi_profile.to_person(item)
            report.people_looked_up += 1

            for lead_id, author in pairs:
                lead = inputs[lead_id][0]

                job, matches = pick_current_job(lead, person.current_jobs)
                lookup = PersonLookup(
                    person_linkedin_url=url,
                    person_name=person.name or author.name,
                    headline=author.headline,
                    current_company_name=job.company_name if job else None,
                    current_company_linkedin_url=job.company_linkedin_url if job else None,
                    matches_lead=matches,
                    raw=item,
                )
                lookup_id, _ = contacts_db.insert_person_lookup(
                    cur, lead_id, lookup, signal_id=author.signal_id, run_id=run_id, fetched_at=now
                )

                if not matches:
                    print(
                        f"[contacts] lead={lead_id} {lead.display_name}: {lookup.person_name} "
                        "names this company in the headline but "
                        f"currently works at {lookup.current_company_name}; email not attached"
                    )
                    continue
                report.people_matched += 1

                for email in person.emails:
                    if contacts_db.insert_contact(
                        cur, lead_id, email, person_lookup_id=lookup_id, run_id=run_id, found_at=now
                    ):
                        report.emails_from_people += 1
                        _note_changed_email(report, emails_before, lead_id, email.value)
    conn.commit()


def _read_homepages(
    conn: Any,
    inputs: dict[int, tuple[LeadForContacts, list[AuthorRef]]],
    *,
    profiles: dict[int, CompanyProfile],
    existing: dict[int, list[SavedContact]],
    emails_before: dict[int, list[str]],
    run_id: int | None,
    now: dt.datetime,
    config: ContactsConfig,
    report: ContactsReport,
) -> None:
    targets: dict[int, str] = {}
    for lead_id in inputs:
        profile = profiles.get(lead_id)
        if profile is None or not profile.website:
            continue
        if any(saved.contact.source is ContactSource.WEBSITE for saved in existing.get(lead_id, [])):
            continue
        targets[lead_id] = profile.website
    if not targets:
        return

    with ThreadPoolExecutor(max_workers=config.homepage_workers) as pool:
        pages = dict(zip(targets, pool.map(website.fetch_homepage, targets.values()), strict=True))

    with conn.cursor() as cur:
        for lead_id, page in pages.items():
            if page.error or page.html is None or page.final_url is None:
                report.homepage_errors[lead_id] = page.error or "no content"
                print(f"[contacts] lead={lead_id} homepage unreachable {targets[lead_id]}: {page.error}")
                continue

            domain = website.registrable_domain(page.final_url)
            if not domain or "." not in domain or domain in config.shared_hosts:
                report.shared_hosts[lead_id] = domain
                print(
                    f"[contacts] lead={lead_id} homepage ended up at {page.final_url}, not the company's "
                    "own site, skipping"
                )
                continue

            emails = website.extract_emails(page.html, page.final_url)
            for contact in website.to_contacts(emails, page.final_url):
                if contacts_db.insert_contact(
                    cur, lead_id, contact, person_lookup_id=None, run_id=run_id, found_at=now
                ):
                    report.emails_from_websites += 1
                    _note_changed_email(report, emails_before, lead_id, contact.value)

            written = contacts_db.set_domain_if_empty(cur, lead_id, domain)
            if written.outcome == "taken":
                report.domain_conflicts[lead_id] = written.other_lead_id
                print(
                    f"[contacts] lead={lead_id}: its website domain already belongs to "
                    f"lead={written.other_lead_id}; "
                    "the two rows may be the same company. Not written, needs a human"
                )
    conn.commit()


def _note_changed_email(
    report: ContactsReport, emails_before: dict[int, list[str]], lead_id: int, value: str
) -> None:
    old = emails_before.get(lead_id)
    if not old:
        return
    if value.lower() in {v.lower() for v in old}:
        return

    new, _ = report.changed_emails.setdefault(lead_id, ([], list(old)))
    if value.lower() not in {v.lower() for v in new}:
        new.append(value)


def card_contacts(cur: Any, lead_ids: Sequence[int]) -> dict[int, CardContacts]:
    """For card building: each company's emails, website, overview and author relations. Read-only."""
    config = load_contacts_config()
    inputs = contacts_db.contact_inputs(cur, lead_ids)
    ids = list(inputs)
    profiles = contacts_db.latest_profiles(cur, ids)
    lookups = contacts_db.person_lookups_for(cur, ids)
    saved = contacts_db.contacts_for(cur, ids)

    out: dict[int, CardContacts] = {lead_id: NO_CONTACTS for lead_id in lead_ids}
    for lead_id, (lead, authors) in inputs.items():
        by_url = {
            harvestapi_profile.clean_profile_url(s.lookup.person_linkedin_url): s
            for s in lookups.get(lead_id, [])
        }
        lookup_by_id = {s.id: s for s in lookups.get(lead_id, [])}

        people = _card_people(lead, authors, by_url=by_url, config=config)

        profile = profiles.get(lead_id)
        if lead.domain:
            website_url = f"https://{lead.domain}"
        elif profile and profile.website:
            website_url = profile.website
        else:
            website_url = None
        lead_domain = website.registrable_domain(website_url) if website_url else None

        emails = []
        for c in saved.get(lead_id, []):
            if c.contact.channel != ContactChannel.EMAIL:
                continue
            found = lookup_by_id.get(c.person_lookup_id) if c.person_lookup_id else None
            emails.append(
                CardEmail(
                    value=c.contact.value,
                    source=c.contact.source,
                    source_url=c.contact.source_url,
                    person_name=found.lookup.person_name if found else None,
                    email_status=c.contact.email_status,
                    catch_all=c.contact.catch_all,
                    found_in_google=c.contact.found_in_google,
                    quality_score=c.contact.quality_score,
                    other_company=_other_company(c.contact.value, found, lead, lead_domain),
                )
            )

        slug_or_id = lead.linkedin_slug or lead.linkedin_company_id
        company_page_url = f"https://www.linkedin.com/company/{slug_or_id}/" if slug_or_id else None

        out[lead_id] = CardContacts(
            website_url=website_url,
            company_page_url=company_page_url,
            profile=profile,
            emails=tuple(emails),
            people=people,
        )
    return out


def _other_company(
    email: str,
    found: SavedPersonLookup | None,
    lead: LeadForContacts,
    lead_domain: str | None,
) -> str | None:
    if found is None:
        return None
    email_domain = website.registrable_domain(email.rsplit("@", 1)[-1])
    if email_domain == lead_domain:
        return None

    for job, job_website in harvestapi_profile.current_jobs_with_websites(found.lookup.raw):
        if job_matches_lead(lead, job) or not job_website:
            continue
        if website.registrable_domain(job_website) == email_domain:
            return job.company_name
    return None


def _card_people(
    lead: LeadForContacts,
    authors: list[AuthorRef],
    *,
    by_url: dict[str, SavedPersonLookup],
    config: ContactsConfig,
) -> tuple[CardPerson, ...]:
    people: list[CardPerson] = []
    seen: set[str] = set()
    for author in authors:
        key = author.url if author.is_company_page else harvestapi_profile.clean_profile_url(author.url)
        if key in seen:
            continue
        seen.add(key)

        kind = classify_author(
            lead, author, common_words=config.common_words, max_short_length=config.max_short_length
        )
        position = current = None

        if kind is AuthorKind.OWN_PAGE:
            relation = CardRelation.OWN_PAGE
        elif kind is AuthorKind.OTHER_PAGE:
            relation = CardRelation.OTHER_PAGE
        elif kind is AuthorKind.PARTIAL_NAME:
            relation = CardRelation.UNCLEAR
        elif kind is AuthorKind.NAMED_IN_HEADLINE:
            found = by_url.get(key)
            if found is None:
                relation = CardRelation.NOT_LOOKED_UP
            elif found.lookup.matches_lead:
                relation = CardRelation.MEMBER
                job, _ = pick_current_job(lead, harvestapi_profile.to_person(found.lookup.raw).current_jobs)
                position = job.position if job else None
            else:
                relation = CardRelation.LEFT
                current = found.lookup.current_company_name
        else:
            relation = CardRelation.NOT_MEMBER

        profile_url = key
        if author.is_company_page and (slug := linkedin_company_slug(author.url)):
            profile_url = f"https://www.linkedin.com/company/{slug}/"

        people.append(
            CardPerson(
                name=author.name,
                relation=relation,
                position=position,
                current_company=current,
                profile_url=profile_url,
                post_url=author.post_url,
            )
        )
    return tuple(people)
