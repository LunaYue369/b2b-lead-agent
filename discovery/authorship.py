"""How a post author relates to a company: one of the cases P1 to P9. Pure."""

from __future__ import annotations

from models import (
    AuthorKind,
    AuthorRef,
    CurrentJob,
    LeadForContacts,
    linkedin_company_slug,
    normalize_company_name,
)


def name_too_common(normalized_name: str, *, common_words: frozenset[str], max_short_length: int) -> bool:
    """Whether case P8 holds: a one-word company name that is too short or a common English word."""
    tokens = normalized_name.split()
    if len(tokens) != 1:
        return False
    word = tokens[0]
    return len(word) <= max_short_length or word in common_words


def classify_author(
    lead: LeadForContacts,
    author: AuthorRef,
    *,
    common_words: frozenset[str],
    max_short_length: int,
) -> AuthorKind:
    """Classify an author for free, from the profile URL and headline only."""
    if author.is_company_page:
        return _classify_company_page(lead, author)

    if name_too_common(lead.normalized_name, common_words=common_words, max_short_length=max_short_length):
        return AuthorKind.NAME_TOO_COMMON

    headline = normalize_company_name(author.headline or "")

    if f" {lead.normalized_name} " in f" {headline} ":
        return AuthorKind.NAMED_IN_HEADLINE

    name_words = [w for w in lead.normalized_name.split() if len(w) >= 3 and w not in common_words]
    headline_words = set(headline.split())
    if len(lead.normalized_name.split()) > 1 and any(w in headline_words for w in name_words):
        return AuthorKind.PARTIAL_NAME

    return AuthorKind.NOT_NAMED


def _classify_company_page(lead: LeadForContacts, author: AuthorRef) -> AuthorKind:
    if lead.linkedin_slug:
        return (
            AuthorKind.OWN_PAGE
            if linkedin_company_slug(author.url) == lead.linkedin_slug
            else AuthorKind.OTHER_PAGE
        )
    if normalize_company_name(author.name) == lead.normalized_name:
        return AuthorKind.OWN_PAGE
    return AuthorKind.OTHER_PAGE


def job_matches_lead(lead: LeadForContacts, job: CurrentJob) -> bool:
    """After a paid lookup: whether this current job is at the lead company."""
    if job.company_id and lead.linkedin_company_id:
        return job.company_id == lead.linkedin_company_id
    if job.company_slug and lead.linkedin_slug:
        return job.company_slug.lower() == lead.linkedin_slug
    if job.company_name:
        return normalize_company_name(job.company_name) == lead.normalized_name
    return False


def pick_current_job(lead: LeadForContacts, jobs: tuple[CurrentJob, ...]) -> tuple[CurrentJob | None, bool]:
    """After a paid lookup: choose the current job to store, and whether it matches the lead."""
    for job in jobs:
        if job_matches_lead(lead, job):
            return job, True
    return (jobs[0] if jobs else None), False
