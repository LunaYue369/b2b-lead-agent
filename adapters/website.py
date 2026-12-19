"""Fetches a company homepage and picks out the email addresses that belong to that company. Free."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import unquote

import httpx

from models import ContactChannel, ContactSource, FoundContact, normalize_domain

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0 Safari/537.36"
)

TIMEOUT_SECONDS = 15.0

MAX_CHARS = 2_000_000

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_CF_EMAIL = re.compile(r'(?:data-cfemail="|/cdn-cgi/l/email-protection#)([0-9a-fA-F]+)')

_TWO_PART_SUFFIXES = frozenset(
    {
        "co.uk",
        "org.uk",
        "ac.uk",
        "com.au",
        "net.au",
        "org.au",
        "co.jp",
        "co.kr",
        "co.nz",
        "co.in",
        "co.za",
        "com.cn",
        "net.cn",
        "org.cn",
        "com.hk",
        "com.tw",
        "com.sg",
        "com.my",
        "com.br",
        "com.mx",
        "com.tr",
    }
)


@dataclass(frozen=True)
class Homepage:
    """The result of fetching one homepage."""

    requested_url: str
    final_url: str | None
    html: str | None
    error: str | None


def fetch_homepage(url: str) -> Homepage:
    """Fetch a homepage, following redirects. Never raises."""
    target = url if re.match(r"^https?://", url, re.IGNORECASE) else f"http://{url}"

    try:
        response = httpx.get(
            target,
            follow_redirects=True,
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
        )
    except httpx.HTTPError as err:
        return Homepage(requested_url=url, final_url=None, html=None, error=type(err).__name__)

    final_url = str(response.url)
    if response.status_code >= 400:
        return Homepage(
            requested_url=url, final_url=final_url, html=None, error=f"HTTP {response.status_code}"
        )
    return Homepage(requested_url=url, final_url=final_url, html=response.text[:MAX_CHARS], error=None)


def registrable_domain(host_or_url: str) -> str:
    """The registrable domain of a URL or an email address."""
    host = normalize_domain(host_or_url).split(":")[0]
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def extract_emails(page_html: str, site_url: str) -> tuple[str, ...]:
    """Emails on the page whose domain matches the site, in page order, deduplicated. Pure."""
    decoded = [_decode_cloudflare(code) for code in _CF_EMAIL.findall(page_html)]
    text = page_html + "\n" + "\n".join(d for d in decoded if d)

    text = unquote(html.unescape(text))
    candidates = _EMAIL.findall(text)

    site = registrable_domain(site_url)

    seen: set[str] = set()
    kept: list[str] = []
    for email in candidates:
        email = email.strip(".")
        domain = email.rsplit("@", 1)[1]
        if registrable_domain(domain) != site:
            continue
        key = email.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(email)
    return tuple(kept)


def to_contacts(emails: tuple[str, ...], page_url: str) -> tuple[FoundContact, ...]:
    """Wrap emails found on a homepage as FoundContact."""
    return tuple(
        FoundContact(
            channel=ContactChannel.EMAIL,
            value=email,
            source=ContactSource.WEBSITE,
            source_url=page_url,
            email_status=None,
            catch_all=None,
            found_in_google=None,
            quality_score=None,
        )
        for email in emails
    )


def _decode_cloudflare(code: str) -> str | None:
    if len(code) < 4 or len(code) % 2:
        return None
    try:
        key = int(code[:2], 16)
        return "".join(chr(int(code[i : i + 2], 16) ^ key) for i in range(2, len(code), 2))
    except ValueError:
        return None
