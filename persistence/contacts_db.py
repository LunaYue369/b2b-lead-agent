"""Reads and writes for the contact lookup step: four tables, plus filling in leads.domain."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

import psycopg

from models import (
    AuthorRef,
    CompanyProfile,
    ContactChannel,
    ContactSource,
    DomainWrite,
    FoundContact,
    LeadForContacts,
    PersonLookup,
    SavedContact,
    SavedPersonLookup,
    SpendPurpose,
    normalize_domain,
)


def leads_to_contact(cur: psycopg.Cursor, run_id: int, *, min_score: int | None) -> list[int]:
    """Which companies of this run get a card and therefore a contact lookup."""
    cur.execute(
        """
        select id
          from leads
         where last_analyzed_run_id = %s
           and status <> 'in_draft'
           and (%s::int is null or score >= %s::int)
         order by id
        """,
        (run_id, min_score, min_score),
    )
    return [row[0] for row in cur.fetchall()]


def contact_inputs(
    cur: psycopg.Cursor, lead_ids: Sequence[int]
) -> dict[int, tuple[LeadForContacts, list[AuthorRef]]]:
    """Inputs of the lookup: each company's identity and the authors on its evidence."""
    if not lead_ids:
        return {}
    ids = sorted(set(lead_ids))

    cur.execute(
        """
        select id, display_name, normalized_name, identity_kind,
               linkedin_company_id, linkedin_slug, domain
          from leads
         where id = any(%s)
        """,
        (ids,),
    )
    out: dict[int, tuple[LeadForContacts, list[AuthorRef]]] = {
        row[0]: (LeadForContacts(*row), []) for row in cur.fetchall()
    }

    cur.execute(
        """
        select e.lead_id, s.id, s.actor_name, s.actor_headline, s.actor_url, s.actor_type,
               s.url, s.event_at,
               s.reposted_actor_name, s.reposted_actor_headline, s.reposted_actor_url
          from lead_evidence e
          join signals s on s.id = e.signal_id
         where e.lead_id = any(%s)
         order by e.lead_id, s.event_at desc nulls last, s.id desc
        """,
        (ids,),
    )
    for (
        lead_id,
        signal_id,
        name,
        headline,
        url,
        actor_type,
        post_url,
        event_at,
        reposted_name,
        reposted_headline,
        reposted_url,
    ) in cur.fetchall():
        authors = out[lead_id][1]
        authors.append(
            AuthorRef(
                signal_id=signal_id,
                role="poster",
                name=name,
                headline=headline or None,
                url=url,
                is_company_page=actor_type == "company",
                post_url=post_url,
                event_at=event_at,
            )
        )
        if reposted_url:
            authors.append(
                AuthorRef(
                    signal_id=signal_id,
                    role="original_poster",
                    name=reposted_name or "",
                    headline=reposted_headline or None,
                    url=reposted_url,
                    is_company_page="/company/" in reposted_url,
                    post_url=post_url,
                    event_at=event_at,
                )
            )
    return out


def insert_company_profile(
    cur: psycopg.Cursor,
    lead_id: int,
    profile: CompanyProfile,
    *,
    run_id: int | None,
    fetched_at: datetime,
) -> int:
    """Store one company overview; returns the row id."""
    cur.execute(
        """
        insert into company_profiles
            (lead_id, run_id, website, employee_count, employee_count_range,
             founded_year, location, industries, phone, raw, fetched_at)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        returning id
        """,
        (
            lead_id,
            run_id,
            profile.website,
            profile.employee_count,
            profile.employee_count_range,
            profile.founded_year,
            profile.location,
            list(profile.industries),
            profile.phone,
            json.dumps(profile.raw),
            fetched_at,
        ),
    )
    return int(cur.fetchone()[0])


def latest_profiles(cur: psycopg.Cursor, lead_ids: Sequence[int]) -> dict[int, CompanyProfile]:
    """The newest overview of each company."""
    if not lead_ids:
        return {}

    cur.execute(
        """
        select distinct on (lead_id)
               lead_id, website, employee_count, employee_count_range,
               founded_year, location, industries, phone, raw
          from company_profiles
         where lead_id = any(%s)
         order by lead_id, fetched_at desc, id desc
        """,
        (sorted(set(lead_ids)),),
    )

    return {
        lead_id: CompanyProfile(
            website=website,
            employee_count=employee_count,
            employee_count_range=employee_count_range,
            founded_year=founded_year,
            location=location,
            industries=tuple(industries or ()),
            phone=phone,
            raw=raw,
        )
        for (
            lead_id,
            website,
            employee_count,
            employee_count_range,
            founded_year,
            location,
            industries,
            phone,
            raw,
        ) in cur.fetchall()
    }


def insert_person_lookup(
    cur: psycopg.Cursor,
    lead_id: int,
    lookup: PersonLookup,
    *,
    signal_id: int | None,
    run_id: int | None,
    fetched_at: datetime,
) -> tuple[int, bool]:
    """Record a person we paid to look up; returns the row id and whether it is new."""
    cur.execute(
        """
        insert into person_lookups
            (lead_id, signal_id, run_id, person_linkedin_url, person_name, headline,
             current_company_name, current_company_linkedin_url, matches_lead, raw, fetched_at)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        on conflict (lead_id, person_linkedin_url) do nothing
        returning id
        """,
        (
            lead_id,
            signal_id,
            run_id,
            lookup.person_linkedin_url,
            lookup.person_name,
            lookup.headline,
            lookup.current_company_name,
            lookup.current_company_linkedin_url,
            lookup.matches_lead,
            json.dumps(lookup.raw),
            fetched_at,
        ),
    )

    row = cur.fetchone()
    if row is not None:
        return int(row[0]), True

    cur.execute(
        "select id from person_lookups where lead_id = %s and person_linkedin_url = %s",
        (lead_id, lookup.person_linkedin_url),
    )
    return int(cur.fetchone()[0]), False


def person_lookups_for(cur: psycopg.Cursor, lead_ids: Sequence[int]) -> dict[int, list[SavedPersonLookup]]:
    """The people looked up for each company."""
    if not lead_ids:
        return {}

    cur.execute(
        """
        select id, lead_id, signal_id, person_linkedin_url, person_name, headline,
               current_company_name, current_company_linkedin_url, matches_lead, raw, fetched_at
          from person_lookups
         where lead_id = any(%s)
         order by lead_id, fetched_at, id
        """,
        (sorted(set(lead_ids)),),
    )

    out: dict[int, list[SavedPersonLookup]] = {}
    for (
        row_id,
        lead_id,
        signal_id,
        url,
        name,
        headline,
        company_name,
        company_url,
        matches,
        raw,
        fetched_at,
    ) in cur.fetchall():
        out.setdefault(lead_id, []).append(
            SavedPersonLookup(
                id=row_id,
                signal_id=signal_id,
                lookup=PersonLookup(
                    person_linkedin_url=url,
                    person_name=name,
                    headline=headline,
                    current_company_name=company_name,
                    current_company_linkedin_url=company_url,
                    matches_lead=matches,
                    raw=raw,
                ),
                fetched_at=fetched_at,
            )
        )
    return out


def insert_contact(
    cur: psycopg.Cursor,
    lead_id: int,
    contact: FoundContact,
    *,
    person_lookup_id: int | None,
    run_id: int | None,
    found_at: datetime,
) -> bool:
    """Store one email or phone; returns whether it is new."""
    cur.execute(
        """
        insert into lead_contacts
            (lead_id, run_id, person_lookup_id, channel, value, source, source_url,
             email_status, catch_all, found_in_google, quality_score, found_at)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        on conflict (lead_id, channel, lower(value), source) do nothing
        """,
        (
            lead_id,
            run_id,
            person_lookup_id,
            str(contact.channel),
            contact.value,
            str(contact.source),
            contact.source_url,
            contact.email_status,
            contact.catch_all,
            contact.found_in_google,
            contact.quality_score,
            found_at,
        ),
    )
    return cur.rowcount == 1


def contacts_for(cur: psycopg.Cursor, lead_ids: Sequence[int]) -> dict[int, list[SavedContact]]:
    """The contacts found for each company, newest first."""
    if not lead_ids:
        return {}

    cur.execute(
        """
        select id, lead_id, person_lookup_id, channel, value, source, source_url,
               email_status, catch_all, found_in_google, quality_score, found_at
          from lead_contacts
         where lead_id = any(%s)
         order by lead_id, found_at desc, id desc
        """,
        (sorted(set(lead_ids)),),
    )

    out: dict[int, list[SavedContact]] = {}
    for (
        row_id,
        lead_id,
        person_lookup_id,
        channel,
        value,
        source,
        source_url,
        email_status,
        catch_all,
        found_in_google,
        quality_score,
        found_at,
    ) in cur.fetchall():
        out.setdefault(lead_id, []).append(
            SavedContact(
                id=row_id,
                contact=FoundContact(
                    channel=ContactChannel(channel),
                    value=value,
                    source=ContactSource(source),
                    source_url=source_url,
                    email_status=email_status,
                    catch_all=catch_all,
                    found_in_google=found_in_google,
                    quality_score=quality_score,
                ),
                person_lookup_id=person_lookup_id,
                found_at=found_at,
            )
        )
    return out


def record_spend(
    cur: psycopg.Cursor,
    *,
    actor: str,
    purpose: SpendPurpose,
    item_count: int,
    cost_usd: Decimal,
    run_id: int | None,
    lead_id: int | None,
    called_at: datetime,
) -> None:
    """Record what one paid actor call cost."""
    if not isinstance(cost_usd, Decimal):
        raise TypeError(f"cost_usd must be a Decimal, got {type(cost_usd).__name__}: {cost_usd!r}")

    cur.execute(
        """
        insert into actor_spend (run_id, lead_id, actor, purpose, item_count, cost_usd, called_at)
        values (%s, %s, %s, %s, %s, %s, %s)
        """,
        (run_id, lead_id, actor, str(purpose), item_count, cost_usd, called_at),
    )


def spend_since(cur: psycopg.Cursor, *, since: datetime) -> Decimal:
    """Total spent on paid actors since a moment; feeds the monthly cap."""
    cur.execute(
        "select coalesce(sum(cost_usd), 0) from actor_spend where called_at >= %s",
        (since,),
    )
    return Decimal(cur.fetchone()[0])


def set_domain_if_empty(cur: psycopg.Cursor, lead_id: int, domain: str) -> DomainWrite:
    """Write a website domain into leads.domain, only if empty and not held by another lead."""
    if normalize_domain(domain) != domain:
        raise ValueError(
            f"normalize the domain before passing it in: got {domain!r}, normalized it is "
            f"{normalize_domain(domain)!r}"
        )

    cur.execute("select domain from leads where id = %s", (lead_id,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"no row with id={lead_id} in leads")
    if row[0] is not None:
        return DomainWrite(outcome="kept", other_lead_id=None)

    cur.execute("select id from leads where domain = %s and id <> %s", (domain, lead_id))
    taken = cur.fetchone()
    if taken is not None:
        return DomainWrite(outcome="taken", other_lead_id=int(taken[0]))

    cur.execute(
        "update leads set domain = %s, updated_at = now() where id = %s and domain is null",
        (domain, lead_id),
    )
    if cur.rowcount != 1:
        return DomainWrite(outcome="kept", other_lead_id=None)
    return DomainWrite(outcome="written", other_lead_id=None)
