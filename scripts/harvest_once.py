"""Runs one real harvest and saves the raw dataset under data/. Costs money."""

from __future__ import annotations

import argparse
import pathlib
from datetime import UTC, datetime

from adapters import harvestapi_posts

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    """Parse arguments, harvest, save the raw JSON and print a short summary."""
    parser = argparse.ArgumentParser(description="Run one HarvestAPI harvest and save the raw data")
    parser.add_argument("queries", nargs="+", help="queries to run, one argument each")
    parser.add_argument(
        "--max-posts",
        type=int,
        default=40,
        help="limit per query, not in total; the total is about the number of queries times this value",
    )
    parser.add_argument("--posted-limit", default="month", help="time range: 24h / week / month")
    args = parser.parse_args()

    print(f"[harvest] {len(args.queries)} queries, at most {args.max_posts} posts each")
    for i, query in enumerate(args.queries, 1):
        print(f"  {i}. {query}")

    signals, billed, raw_items = harvestapi_posts.from_apify(
        args.queries,
        max_posts_per_query=args.max_posts,
        posted_limit=args.posted_limit,
    )

    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    out_path = DATA_DIR / f"harvest_{stamp}.json.gz"
    harvestapi_posts.write_dataset(out_path, raw_items)

    print()
    print(f"[harvest] {billed} billed items, {len(raw_items)} raw items saved")
    print(f"[harvest] {len(signals)} of them are posts (a difference means the dataset also holds comments)")
    print(f"[harvest] written to {out_path}")


if __name__ == "__main__":
    main()
