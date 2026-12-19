"""LinkedIn post search via the HarvestAPI actor. Translates vendor items into RawSignal and nothing else."""

from __future__ import annotations

import gzip
import json
import pathlib
from datetime import datetime

from adapters import apify
from models import ActorType, CompanyRef, QuerySpec, RawSignal, RepostedFrom, SourceType

ACTOR_ID = "harvestapi~linkedin-post-search"

SOURCE_NAME = "harvestapi_posts"


def _parse_posted_at(item: dict) -> datetime:
    posted = (item.get("postedAt") or {}).get("date")
    if not posted:
        raise ValueError(f"postedAt.date is missing, external_id={item.get('id')!r}")
    return datetime.fromisoformat(posted.replace("Z", "+00:00"))


def _actor_company(author: dict, external_id: object) -> CompanyRef | None:
    if author.get("type") != "company":
        return None

    name = author.get("name")
    if not name:
        raise ValueError(
            f"company-page author has no name: id={author.get('id')!r} "
            f"linkedinUrl={author.get('linkedinUrl')!r} external_id={external_id!r}"
        )

    return CompanyRef(
        name=name,
        linkedin_company_id=str(author["id"]),
        linkedin_url=author.get("linkedinUrl"),
        domain=None,
    )


def _mentioned_companies(item: dict) -> tuple[CompanyRef, ...]:
    out: list[CompanyRef] = []

    for attr in item.get("contentAttributes") or []:
        if attr.get("type") != "COMPANY_NAME":
            continue

        company = attr.get("company") or {}
        if not company.get("name"):
            continue

        out.append(
            CompanyRef(
                name=company["name"],
                linkedin_company_id=str(company["id"]) if company.get("id") else None,
                linkedin_url=company.get("linkedinUrl"),
                domain=None,
            )
        )

    return tuple(out)


def _assert_author_invariant(author: dict, external_id: object) -> None:
    has_company_id = author.get("companyId") is not None
    is_company_actor = author.get("type") == "company"
    if has_company_id != is_company_actor:
        raise ValueError(
            f"author invariant broken: companyId={author.get('companyId')!r} "
            f"type={author.get('type')!r} external_id={external_id!r}"
        )


def _reposted_from(item: dict) -> RepostedFrom | None:
    repost = item.get("repost")
    if not repost:
        return None

    author = repost.get("author") or {}
    _assert_author_invariant(author, repost.get("id"))

    external_id = repost.get("id")
    if not external_id:
        raise ValueError(f"repost has no id, outer external_id={item.get('id')!r}")

    return RepostedFrom(
        external_id=str(external_id),
        url=repost.get("linkedinUrl") or "",
        text=repost.get("content") or "",
        actor_name=author.get("name") or "",
        actor_headline=author.get("info") or "",
        actor_url=author.get("linkedinUrl") or "",
        actor_type=ActorType(author.get("type") or "profile"),
        actor_company=_actor_company(author, external_id),
        mentioned_companies=_mentioned_companies(repost),
        observed_at=_parse_posted_at(repost),
    )


def to_raw_signal(item: dict) -> RawSignal:
    """Translate one raw post item into a RawSignal."""
    author = item.get("author") or {}
    _assert_author_invariant(author, item.get("id"))

    external_id = item.get("id")
    if not external_id:
        raise ValueError(f"raw item has no id: {str(item)[:200]}")

    query_search = (item.get("query") or {}).get("search") or ""

    return RawSignal(
        source=SOURCE_NAME,
        source_type=SourceType.LINKEDIN_POST,
        external_id=str(external_id),
        url=item.get("linkedinUrl") or "",
        text=item.get("content") or "",
        query_search=query_search,
        actor_name=author.get("name") or "",
        actor_headline=author.get("info") or "",
        actor_url=author.get("linkedinUrl") or "",
        actor_type=ActorType(author.get("type") or "profile"),
        actor_company=_actor_company(author, item.get("id")),
        mentioned_companies=_mentioned_companies(item),
        reposted_from=_reposted_from(item),
        observed_at=_parse_posted_at(item),
        raw=item,
    )


def _is_post(item: dict) -> bool:
    return item.get("type") != "comment"


def read_dataset(path: str | pathlib.Path) -> list[dict]:
    """Read a saved dataset file into raw items; accepts gzip or plain JSON."""
    file = pathlib.Path(path)
    if file.suffix == ".gz":
        return json.loads(gzip.decompress(file.read_bytes()).decode("utf-8"))
    return json.loads(file.read_text(encoding="utf-8"))


def write_dataset(path: str | pathlib.Path, raw_items: list[dict]) -> None:
    """Save raw items as gzip-compressed JSON."""
    file = pathlib.Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(raw_items, ensure_ascii=False, indent=2).encode("utf-8")

    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(payload, 9))
    tmp.replace(file)


def from_file(path: str | pathlib.Path) -> list[RawSignal]:
    """Read signals from a saved dataset file. Free; the main entry point for development."""
    raw_items = read_dataset(path)

    posts = [item for item in raw_items if _is_post(item)]

    return [to_raw_signal(item) for item in posts]


def build_input(
    queries: list[str],
    *,
    max_posts_per_query: int,
    posted_limit: str = "month",
    posted_since: str | None = None,
    sort_by: str = "relevance",
    scrape_comments: bool = False,
    scrape_reactions: bool = False,
    filters: dict[str, str] | None = None,
) -> dict:
    """Build the actor input, kept separate so it can be tested without spending."""
    window = {"postedLimitDate": posted_since} if posted_since else {"postedLimit": posted_limit}
    return {
        **(filters or {}),
        "searchQueries": queries,
        "maxPosts": max_posts_per_query,
        **window,
        "sortBy": sort_by,
        "scrapeComments": scrape_comments,
        "scrapeReactions": scrape_reactions,
    }


def from_apify(
    queries: list[str],
    *,
    max_posts_per_query: int = 20,
    posted_limit: str = "month",
    posted_since: str | None = None,
    sort_by: str = "relevance",
    poll_seconds: float = 5.0,
    timeout_seconds: float = 900.0,
    filters: dict[str, str] | None = None,
) -> tuple[list[RawSignal], int, list[dict]]:
    """Run one real harvest on Apify. Costs money."""
    raw_items = apify.run_actor(
        ACTOR_ID,
        build_input(
            queries,
            max_posts_per_query=max_posts_per_query,
            posted_limit=posted_limit,
            posted_since=posted_since,
            sort_by=sort_by,
            filters=filters,
        ),
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
    ).items

    billed_item_count = len(raw_items)
    posts = [item for item in raw_items if _is_post(item)]
    print(f"[apify] billed {billed_item_count} items, {len(posts)} of them posts")

    return [to_raw_signal(item) for item in posts], billed_item_count, raw_items


class HarvestApiPostsAdapter:
    """The live SourceAdapter: one Apify run per query."""

    name = SOURCE_NAME

    def __init__(
        self,
        *,
        posted_limit: str = "month",
        posted_since: str | None = None,
        sort_by: str = "relevance",
        poll_seconds: float = 5.0,
        timeout_seconds: float = 900.0,
        dump_path: str | pathlib.Path | None = None,
    ) -> None:
        self._posted_limit = posted_limit
        self._posted_since = posted_since
        self._sort_by = sort_by
        self._poll_seconds = poll_seconds
        self._timeout_seconds = timeout_seconds

        self._dump_path = pathlib.Path(dump_path) if dump_path else None
        self._collected: list[dict] = []
        self._billed: int | None = None

    def fetch(self, spec: QuerySpec, *, max_items: int) -> list[RawSignal]:
        if spec.source_type is not SourceType.LINKEDIN_POST:
            raise ValueError(
                f"this adapter only runs linkedin_post, got {spec.source_type} (query_id={spec.query_id})"
            )

        self._billed = None

        signals, billed, raw_items = from_apify(
            [spec.text],
            max_posts_per_query=max_items,
            posted_limit=self._posted_limit,
            posted_since=self._posted_since,
            sort_by=self._sort_by,
            poll_seconds=self._poll_seconds,
            timeout_seconds=self._timeout_seconds,
            filters=spec.filters,
        )
        self._billed = billed

        if self._dump_path is not None:
            self._collected.extend(raw_items)
            write_dataset(self._dump_path, self._collected)
            print(f"[apify] raw data saved to {self._dump_path} ({len(self._collected)} items so far)")

        return signals

    def billed_items(self) -> int:
        if self._billed is None:
            raise RuntimeError("fetch has not run yet, there is no billed count")
        return self._billed


class RecordedPostsAdapter:
    """Replays a saved dataset. No network, no cost."""

    name = SOURCE_NAME

    def __init__(self, path: str | pathlib.Path) -> None:
        self._signals = from_file(path)
        self._path = str(path)
        self._available = sorted({signal.query_search for signal in self._signals})
        self._billed: int | None = None

    def fetch(self, spec: QuerySpec, *, max_items: int) -> list[RawSignal]:
        matched = [signal for signal in self._signals if signal.query_search == spec.text]
        if not matched:
            print(f"[replay] warning: {self._path} has no data for this query: {spec.text!r}")
            print(f"[replay] the file has these queries: {self._available}")
        matched = matched[:max_items]
        self._billed = len(matched)
        return matched

    def billed_items(self) -> int:
        if self._billed is None:
            raise RuntimeError("fetch has not run yet, there is no billed count")
        return self._billed
