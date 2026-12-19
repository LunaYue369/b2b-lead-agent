"""How lead cards reach Slack. Shared by the scheduled and the interactive path."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field, replace
from typing import Any

from delivery import send
from delivery.cards import Digest, choose, load_card_config
from models import (
    NO_CONTACTS,
    CardContacts,
    CardQuote,
    CardSource,
    LeadCard,
    LeadStatus,
    RunStatus,
    find_quote,
)
from persistence import discovery_db, lead_db
from triggers.contacts import card_contacts


def build_cards(
    sources: dict[int, CardSource], contacts: dict[int, CardContacts]
) -> tuple[list[LeadCard], list[str]]:
    """Turn database material into cards, leaving out companies being drafted for. Pure."""
    cards: list[LeadCard] = []

    skipped: list[str] = []

    ranked = sorted(sources.items(), key=lambda item: (-item[1].score, item[0]))

    for lead_id, source in ranked:
        if source.status == str(LeadStatus.IN_DRAFT):
            skipped.append(f"lead={lead_id} {source.display_name} is already being drafted, skipped")
            continue

        cards.append(
            LeadCard(
                lead_id=lead_id,
                display_name=source.display_name,
                score=source.score,
                icp_fit=source.icp_fit,
                signal_strength=source.signal_strength,
                seniority=source.seniority,
                moq_fit=source.moq_fit,
                recency=source.recency,
                reachability=source.reachability,
                corroboration=source.corroboration,
                analysis=source.analysis,
                **_place_quotes(source),
                contacts=contacts.get(lead_id, NO_CONTACTS),
            )
        )

    return cards, skipped


def _place_quotes(source: CardSource) -> dict:
    quotes = source.quotes[:3]

    lines = [line.strip() for line in source.quotes_mean.splitlines() if line.strip()]
    if len(lines) != len(source.quotes):
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])", source.quotes_mean) if s.strip()
        ]
        if len(sentences) == len(source.quotes):
            lines = sentences
    means = lines if len(lines) == len(source.quotes) else None

    placed: dict[int, list[CardQuote]] = {}
    unplaced: list[CardQuote] = []
    for i, text in enumerate(quotes):
        quote = CardQuote(text=text, meaning=means[i] if means else None)
        found = find_quote(text, ["\n".join(t) for t in source.evidence_texts])
        if found is None:
            unplaced.append(quote)
        else:
            placed.setdefault(found[0], []).append(quote)

    return {
        "evidence": tuple(
            replace(item, quotes=tuple(placed.get(i, []))) for i, item in enumerate(source.evidence)
        ),
        "unplaced_quotes": tuple(unplaced),
        "unpaired_means": "" if means else source.quotes_mean,
    }


def push_digest(cur: Any, *, run_id: int, now: dt.datetime) -> int:
    """Push the leads scored in this run to Slack and record the ones that went out."""
    card_config = load_card_config()

    sources = lead_db.card_sources(cur, run_id)

    cards, skipped = build_cards(sources, card_contacts(cur, list(sources)))
    for line in skipped:
        print(f"[card] {line}")

    digest = choose(cards, config=card_config)

    status = discovery_db.run_status(cur, run_id)

    pushed = send.post_digest(
        send.build_client(),
        send.read_channel(),
        digest,
        run_id=run_id,
        company_count=len(sources),
        weights=card_config.weights,
        origin=None,
        failed=status is RunStatus.FAILED,
    )
    print(
        f"\npushed: 1 summary + {len(pushed.posted)} cards "
        f"(A {len(digest.a)}, B {len(digest.b)}, C below the line {len(digest.c)})"
    )
    for lead_id, code in pushed.failures.items():
        print(f"[slack] lead={lead_id} failed to send: {code}")

    lead_db.mark_pushed(cur, pushed.pushed_lead_ids, run_id=run_id, now=now)
    return len(pushed.posted)


@dataclass(frozen=True)
class InteractivePush:
    """The tally of push_interactive, used for the reply to the user."""

    harvested: int
    analyzed: int
    qualified: int
    best_score: int | None
    posted: int
    below_line: int = 0
    failures: dict[int, str] = field(default_factory=dict)
    summary_ts: str | None = None
    already_pushed: int = 0
    run_failed: bool = False


def push_interactive(
    cur: Any, client: Any, channel: str, *, run_id: int, now: dt.datetime, origin: str | None
) -> InteractivePush:
    """After an interactive run, push its cards to the channel top level."""
    card_config = load_card_config()

    status = discovery_db.run_status(cur, run_id)
    if status is RunStatus.FAILED:
        return InteractivePush(
            harvested=0, analyzed=0, qualified=0, best_score=None, posted=0, run_failed=True
        )

    harvested = discovery_db.run_raw_result_count(cur, run_id)

    sources = lead_db.card_sources(cur, run_id)

    cards, skipped = build_cards(sources, card_contacts(cur, list(sources)))
    for line in skipped:
        print(f"[card] {line}")

    qualified = [card for card in cards if card.score >= card_config.qualified_score]
    best_score = cards[0].score if cards else None

    below = (
        [card for card in cards if card.score < card_config.qualified_score]
        if card_config.push_below_line
        else []
    )
    if not qualified and not below:
        return InteractivePush(
            harvested=harvested, analyzed=len(sources), qualified=0, best_score=best_score, posted=0
        )

    already = lead_db.pushed_in_run(cur, run_id)
    if already:
        print(f"[card] run {run_id} already pushed {len(already)} cards, not sending again")
        return InteractivePush(
            harvested=harvested,
            analyzed=len(sources),
            qualified=len(qualified),
            best_score=best_score,
            posted=0,
            already_pushed=len(already),
        )

    digest = Digest(
        a=tuple(card for card in qualified if card.score >= card_config.a_score),
        b=tuple(card for card in qualified if card.score < card_config.a_score),
        c=tuple(below),
        held_back_a=0,
        held_back_b=0,
        review_samples=(),
        review_total=0,
        review_score_range=f"{card_config.review_score}-{card_config.qualified_score - 1}",
    )

    pushed = send.post_digest(
        client,
        channel,
        digest,
        run_id=run_id,
        company_count=len(sources),
        weights=card_config.weights,
        origin=origin,
    )
    for lead_id, code in pushed.failures.items():
        print(f"[slack] lead={lead_id} failed to send: {code}")

    lead_db.mark_pushed(cur, pushed.pushed_lead_ids, run_id=run_id, now=now)

    return InteractivePush(
        harvested=harvested,
        analyzed=len(sources),
        qualified=len(qualified),
        best_score=best_score,
        posted=len(pushed.posted),
        below_line=sum(1 for card in below if card.lead_id in pushed.posted),
        failures=dict(pushed.failures),
        summary_ts=pushed.summary_ts,
    )
