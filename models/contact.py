"""Vocabulary of the contact lookup step: company profiles, people looked up, contacts found, money spent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class ContactChannel(StrEnum):
    """What kind of contact this is. Mirrors the CHECK on lead_contacts.channel."""

    EMAIL = "email"
    PHONE = "phone"


class ContactSource(StrEnum):
    """Where a contact was found. Mirrors the CHECK on lead_contacts.source."""

    WEBSITE = "website"
    LINKEDIN_EMAIL_SEARCH = "linkedin_email_search"


class SpendPurpose(StrEnum):
    """Why a paid actor was called. Mirrors the CHECK on actor_spend.purpose."""

    COMPANY_PROFILE = "company_profile"
    PERSON_EMAIL = "person_email"


class AuthorKind(StrEnum):
    """How an author relates to the company, judged from free information only."""

    OWN_PAGE = "own_page"
    OTHER_PAGE = "other_page"
    NAMED_IN_HEADLINE = "named_in_headline"
    NOT_NAMED = "not_named"
    PARTIAL_NAME = "partial_name"
    NAME_TOO_COMMON = "name_too_common"


@dataclass(frozen=True)
class LeadForContacts:
    """The identity columns of a lead that the contact lookup needs."""

    lead_id: int
    display_name: str
    normalized_name: str
    identity_kind: str
    linkedin_company_id: str | None
    linkedin_slug: str | None
    domain: str | None


@dataclass(frozen=True)
class AuthorRef:
    """One author on a piece of evidence: the poster, or the author of the reposted original."""

    signal_id: int
    role: str
    name: str
    headline: str | None
    url: str
    is_company_page: bool
    post_url: str | None
    event_at: datetime | None


@dataclass(frozen=True)
class CompanyProfile:
    """A company overview from the company actor. One row of company_profiles."""

    website: str | None
    employee_count: int | None
    employee_count_range: str | None
    founded_year: int | None
    location: str | None
    industries: tuple[str, ...]
    phone: str | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class PersonLookup:
    """A post author we paid to look up. One row of person_lookups."""

    person_linkedin_url: str
    person_name: str | None
    headline: str | None
    current_company_name: str | None
    current_company_linkedin_url: str | None
    matches_lead: bool
    raw: dict[str, Any]


@dataclass(frozen=True)
class CurrentJob:
    """One job a person holds today. A person can hold several."""

    company_name: str | None
    position: str | None
    company_id: str | None
    company_slug: str | None
    company_linkedin_url: str | None


@dataclass(frozen=True)
class ScrapedPerson:
    """A person returned by the profile actor, not yet matched against any company."""

    linkedin_url: str
    name: str | None
    headline: str | None
    current_jobs: tuple[CurrentJob, ...]
    emails: tuple[FoundContact, ...]
    company_websites: tuple[str, ...]
    raw: dict[str, Any]


@dataclass(frozen=True)
class SavedPersonLookup:
    """A person lookup read back from the database, with its stored columns."""

    id: int
    signal_id: int | None
    lookup: PersonLookup
    fetched_at: datetime


@dataclass(frozen=True)
class FoundContact:
    """An email address or phone number that was found. One row of lead_contacts."""

    channel: ContactChannel
    value: str
    source: ContactSource
    source_url: str | None
    email_status: str | None
    catch_all: bool | None
    found_in_google: bool | None
    quality_score: int | None


@dataclass(frozen=True)
class SavedContact:
    """A contact read back from the database, with its stored columns."""

    id: int
    contact: FoundContact
    person_lookup_id: int | None
    found_at: datetime


@dataclass(frozen=True)
class DomainWrite:
    """The outcome of writing a website domain into leads.domain."""

    outcome: str
    other_lead_id: int | None


class CardRelation(StrEnum):
    """How an author on a card relates to the company; picks the wording of that line."""

    OWN_PAGE = "own_page"
    OTHER_PAGE = "other_page"
    MEMBER = "member"
    NOT_LOOKED_UP = "not_looked_up"
    LEFT = "left"
    NOT_MEMBER = "not_member"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class CardPerson:
    """One author in the contact section of a card."""

    name: str
    relation: CardRelation
    position: str | None
    current_company: str | None
    profile_url: str
    post_url: str | None


@dataclass(frozen=True)
class CardEmail:
    """One email in the contact section of a card, with source and trust."""

    value: str
    source: ContactSource
    source_url: str | None
    person_name: str | None
    email_status: str | None
    catch_all: bool | None
    found_in_google: bool | None
    quality_score: int | None
    other_company: str | None


@dataclass(frozen=True)
class CardContacts:
    """Everything the contact and company sections of one card need."""

    website_url: str | None
    company_page_url: str | None
    profile: CompanyProfile | None
    emails: tuple[CardEmail, ...]
    people: tuple[CardPerson, ...]


NO_CONTACTS = CardContacts(website_url=None, company_page_url=None, profile=None, emails=(), people=())
