"""LinkedIn company details via the HarvestAPI actor: look companies up by id, translate one item to a
CompanyProfile.
"""

from __future__ import annotations

from decimal import Decimal

from adapters import apify
from models import CompanyProfile

ACTOR_ID = "harvestapi~linkedin-company"


def company_url(linkedin_company_id: str) -> str:
    """Build the company page URL the actor accepts from a LinkedIn company id."""
    return f"https://www.linkedin.com/company/{linkedin_company_id}/"


def fetch_companies(linkedin_company_ids: list[str]) -> apify.ActorRun:
    """Look up a batch of companies in one run; returns raw items and the real cost. Costs money."""
    if not linkedin_company_ids:
        return apify.ActorRun(items=[], cost_usd=Decimal("0"), charged_events={})

    return apify.run_actor(ACTOR_ID, {"companies": [company_url(i) for i in linkedin_company_ids]})


def item_company_id(item: dict) -> str:
    """Which company an item is about, used to match items back to the request."""
    return str(item["id"])


def to_profile(item: dict) -> CompanyProfile:
    """Translate one raw item into a CompanyProfile. Pure."""
    website = item.get("website") or None

    employee_count = item.get("employeeCount")
    if not isinstance(employee_count, int) or isinstance(employee_count, bool) or employee_count < 0:
        employee_count = None

    return CompanyProfile(
        website=website,
        employee_count=employee_count,
        employee_count_range=_range_text(item.get("employeeCountRange")),
        founded_year=_founded_year(item.get("foundedOn")),
        location=_headquarter_text(item.get("locations")),
        industries=tuple(i["name"] for i in item.get("industries") or () if i.get("name")),
        phone=None,
        raw=item,
    )


def _range_text(value: dict | None) -> str | None:
    if not value or value.get("start") is None:
        return None
    if value.get("end") is None:
        return f"{value['start']}+"
    return f"{value['start']}-{value['end']}"


def _founded_year(value: dict | None) -> int | None:
    year = (value or {}).get("year")
    if isinstance(year, int) and not isinstance(year, bool) and 1800 <= year <= 2100:
        return year
    return None


def _headquarter_text(locations: list[dict] | None) -> str | None:
    if not locations:
        return None
    chosen = next((loc for loc in locations if loc.get("headquarter")), locations[0])
    return ((chosen.get("parsed") or {}).get("text")) or None
