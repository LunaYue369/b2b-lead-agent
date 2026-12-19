"""Company identity: decides whether two records are the same company."""

from __future__ import annotations

import re
from dataclasses import dataclass

_LEGAL_SUFFIXES = {
    "inc",
    "inc.",
    "llc",
    "l.l.c.",
    "ltd",
    "ltd.",
    "limited",
    "corp",
    "corp.",
    "corporation",
    "co",
    "co.",
    "company",
    "gmbh",
    "ag",
    "sa",
    "s.a.",
    "bv",
    "b.v.",
    "nv",
    "ab",
    "oy",
    "as",
    "pte",
    "pty",
    "plc",
    "sdn",
    "bhd",
    "kk",
    "k.k.",
    "srl",
    "s.r.l.",
    "spa",
    "s.p.a.",
}

_LINKEDIN_COMPANY_SLUG = re.compile(r"linkedin\.com/company/([^/?#]+)", re.IGNORECASE)


def normalize_company_name(name: str) -> str:
    """Normalise a company name. The weakest identity key, used only when the stronger ones are missing."""
    s = name.lower().strip()
    s = re.sub(r"[^\w\s&-]", " ", s)
    tokens = [t for t in s.split() if t and t not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def linkedin_company_slug(url: str) -> str | None:
    """Extract the slug from a LinkedIn company URL, or None. Never guesses."""
    m = _LINKEDIN_COMPANY_SLUG.search(url)
    return m.group(1).lower().rstrip("/") if m else None


def normalize_domain(domain: str) -> str:
    """Normalise a domain: no scheme, no www, no trailing slash, lower case."""
    d = domain.strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = re.sub(r"^www\.", "", d)
    return d.split("/")[0].rstrip(".")


class IdentityUnresolvable(ValueError):
    """There is not even a company name, so no identity key can be built."""


@dataclass(frozen=True)
class CompanyRef:
    """The identity of one company."""

    name: str
    linkedin_company_id: str | None
    linkedin_url: str | None
    domain: str | None

    @property
    def identity_key(self) -> tuple[str, str]:
        if self.linkedin_company_id:
            return ("li_id", self.linkedin_company_id)
        if self.linkedin_url:
            slug = linkedin_company_slug(self.linkedin_url)
            if slug:
                return ("li_slug", slug)
        if self.domain:
            return ("domain", normalize_domain(self.domain))
        key = normalize_company_name(self.name)
        if key:
            return ("name", key)
        raise IdentityUnresolvable(f"cannot build an identity key for {self!r}")

    @property
    def is_weak_identity(self) -> bool:
        return self.identity_key[0] == "name"

    def merge(self, other: CompanyRef) -> CompanyRef:
        if self.identity_key != other.identity_key:
            raise ValueError(
                f"identity keys differ, cannot merge: {self.identity_key} vs {other.identity_key}"
            )
        return CompanyRef(
            name=self.name or other.name,
            linkedin_company_id=self.linkedin_company_id or other.linkedin_company_id,
            linkedin_url=self.linkedin_url or other.linkedin_url,
            domain=self.domain or other.domain,
        )
