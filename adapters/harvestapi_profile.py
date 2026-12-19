"""LinkedIn profiles with email search via the HarvestAPI actor: look people up, translate one item to a
ScrapedPerson.
"""

from __future__ import annotations

from decimal import Decimal
from urllib.parse import urlsplit

from adapters import apify
from models import ContactChannel, ContactSource, CurrentJob, FoundContact, ScrapedPerson

ACTOR_ID = "harvestapi~linkedin-profile-scraper"

MODE_WITH_EMAIL = "Profile details + email search ($10 per 1k)"


def clean_profile_url(url: str) -> str:
    """Reduce a profile URL to one canonical spelling, used as the key for a person."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    return f"{parts.scheme or 'https'}://{parts.netloc.lower()}{path}"


def fetch_profiles(profile_urls: list[str]) -> apify.ActorRun:
    """Look up a batch of people, with email search; returns raw items and the real cost. Costs money."""
    if not profile_urls:
        return apify.ActorRun(items=[], cost_usd=Decimal("0"), charged_events={})

    return apify.run_actor(ACTOR_ID, {"urls": profile_urls, "profileScraperMode": MODE_WITH_EMAIL})


def item_request_url(item: dict) -> str:
    """Which requested URL an item answers."""
    return clean_profile_url(item["originalQuery"]["url"])


def to_person(item: dict) -> ScrapedPerson:
    """Translate one raw item into a ScrapedPerson. Pure."""
    linkedin_url = clean_profile_url(item.get("linkedinUrl") or item["originalQuery"]["url"])

    name = " ".join(part for part in (item.get("firstName"), item.get("lastName")) if part) or None

    return ScrapedPerson(
        linkedin_url=linkedin_url,
        name=name,
        headline=item.get("headline") or None,
        current_jobs=tuple(job for job, _ in current_jobs_with_websites(item)),
        emails=tuple(_email(entry, linkedin_url) for entry in item.get("emails") or () if entry.get("email")),
        company_websites=tuple(
            site["domain"] for site in item.get("companyWebsites") or () if site.get("domain")
        ),
        raw=item,
    )


def current_jobs_with_websites(item: dict) -> tuple[tuple[CurrentJob, str | None], ...]:
    """Every current job of this person, each with that company's website when the item carries one."""
    jobs: list[tuple[CurrentJob, str | None]] = []
    seen: set[tuple[str | None, str | None]] = set()

    present = [
        job for job in item.get("experience") or () if (job.get("endDate") or {}).get("text") == "Present"
    ]
    for raw_job in [*(item.get("currentPosition") or ()), *present]:
        job = _current_job(raw_job)
        key = (job.company_id or job.company_name, job.position)
        if key in seen:
            continue
        seen.add(key)
        jobs.append((job, (raw_job.get("company") or {}).get("website") or None))
    return tuple(jobs)


def _current_job(job: dict) -> CurrentJob:
    url = job.get("companyLinkedinUrl") or None
    if url and "/company/" not in urlsplit(url).path:
        url = None
    return CurrentJob(
        company_name=job.get("companyName") or None,
        position=job.get("position") or None,
        company_id=str(job["companyId"]) if job.get("companyId") else None,
        company_slug=job.get("companyUniversalName") or None,
        company_linkedin_url=url,
    )


def _email(entry: dict, profile_url: str) -> FoundContact:
    score = entry.get("qualityScore")
    if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 100:
        score = None

    return FoundContact(
        channel=ContactChannel.EMAIL,
        value=entry["email"].strip(),
        source=ContactSource.LINKEDIN_EMAIL_SEARCH,
        source_url=profile_url,
        email_status=entry.get("status") or None,
        catch_all=entry.get("catchAllDomain"),
        found_in_google=entry.get("foundInGoogleSearch"),
        quality_score=score,
    )
