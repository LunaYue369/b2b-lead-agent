"""Builds the Slack digest of one run as plain dictionaries. Sends nothing."""

from __future__ import annotations

import json
import pathlib
import random
import re
from dataclasses import dataclass

import yaml

from models import (
    CardContacts,
    CardEmail,
    CardPerson,
    CardQuote,
    CardRelation,
    CompanyProfile,
    ContactSource,
    LeadCard,
)

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "discovery.yaml"

SUMMARY_COLOR = "#4a6785"
BAND_COLORS = {"A": "#2eb886", "B": "#e8912d", "C": "#9e9e9e"}

BAND_LABELS = {"A": "Band A", "B": "Band B", "C": "Band C · below the line"}

COMPANY_MARK = ":office:"
SUMMARY_MARK = ":clipboard:"

OUTER_RULE = "━" * 34

_LLM_LABELS = (
    ("icp_fit", "Is it a device we build?"),
    ("signal_strength", "What just happened?"),
    ("seniority", "Can the speaker decide?"),
    ("moq_fit", "Is the volume in reach of our MOQ?"),
)

_DET_LABELS = (
    ("recency", "How recent is it?"),
    ("reachability", "Can we reach someone?"),
    ("corroboration", "Do independent signals agree?"),
)

ACTION_APPROVE = "lead_approve"
ACTION_SKIP = "lead_skip"
ACTION_REJECT = "lead_reject"

LEAD_BLOCK_PREFIX = "lead:"


@dataclass(frozen=True)
class CardConfig:
    """The band thresholds and quotas of the digest, and whether below-line leads are pushed."""

    a_score: int
    qualified_score: int
    review_score: int
    a_quota: int
    b_quota: int
    review_sample_size: int

    push_below_line: bool

    weights: dict[str, int]


def load_card_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> CardConfig:
    """Read the digest numbers from config/discovery.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    block = raw["delivery"]

    scoring_path = pathlib.Path(path).parent / "scoring.yaml"
    scoring = yaml.safe_load(scoring_path.read_text(encoding="utf-8"))
    weights = {**scoring["weights"]["llm"], **scoring["weights"]["det"]}

    config = CardConfig(
        a_score=int(block["a_score"]),
        qualified_score=int(raw["qualified_score"]),
        review_score=int(raw["review_score"]),
        a_quota=int(block["a_quota"]),
        b_quota=int(block["b_quota"]),
        review_sample_size=int(block["review_sample_size"]),
        push_below_line=bool(block["push_below_line"]),
        weights=weights,
    )

    if config.a_score <= config.qualified_score:
        raise ValueError(
            f"a_score={config.a_score} is not above qualified_score={config.qualified_score}, "
            f"so band B would always be empty"
        )
    if config.review_score >= config.qualified_score:
        raise ValueError(
            f"review_score={config.review_score} is not below "
            f"qualified_score={config.qualified_score}, so the review band would overlap the pushed band"
        )
    if config.a_quota < 1 or config.b_quota < 1:
        raise ValueError(f"quotas must be at least 1: a_quota={config.a_quota} b_quota={config.b_quota}")

    return config


@dataclass(frozen=True)
class Digest:
    """What goes into one digest, already banded and truncated."""

    a: tuple[LeadCard, ...]
    b: tuple[LeadCard, ...]
    c: tuple[LeadCard, ...]
    held_back_a: int
    held_back_b: int
    review_samples: tuple[LeadCard, ...]
    review_total: int

    review_score_range: str

    @property
    def pushed_count(self) -> int:
        return len(self.a) + len(self.b) + len(self.c)

    @property
    def qualified_count(self) -> int:
        return len(self.a) + len(self.b)

    @property
    def held_back_count(self) -> int:
        return self.held_back_a + self.held_back_b


def choose(cards: list[LeadCard], *, config: CardConfig, rng: random.Random | None = None) -> Digest:
    """Band the scored leads, apply the quotas and pick the folded section."""
    rng = rng or random.Random()
    ranked = sorted(cards, key=lambda card: (-card.score, card.lead_id))

    a_all = [c for c in ranked if c.score >= config.a_score]
    b_all = [c for c in ranked if config.qualified_score <= c.score < config.a_score]
    review_all = [c for c in ranked if config.review_score <= c.score < config.qualified_score]

    a = tuple(a_all[: config.a_quota])
    b = tuple(b_all[: config.b_quota])

    if config.push_below_line:
        return Digest(
            a=a,
            b=b,
            c=tuple(c for c in ranked if c.score < config.qualified_score),
            held_back_a=len(a_all) - len(a),
            held_back_b=len(b_all) - len(b),
            review_samples=(),
            review_total=len(review_all),
            review_score_range=f"{config.review_score}-{config.qualified_score - 1}",
        )

    sample_size = min(config.review_sample_size, len(review_all))
    samples = rng.sample(review_all, sample_size) if sample_size else []
    samples.sort(key=lambda card: (-card.score, card.lead_id))

    return Digest(
        a=a,
        b=b,
        c=(),
        held_back_a=len(a_all) - len(a),
        held_back_b=len(b_all) - len(b),
        review_samples=tuple(samples),
        review_total=len(review_all),
        review_score_range=f"{config.review_score}-{config.qualified_score - 1}",
    )


def _score_table(card: LeadCard, weights: dict[str, int]) -> list[dict]:
    labels = []
    values = []
    for field, label in _LLM_LABELS + _DET_LABELS:
        labels.append(f"*{label}*  (weight {weights[field]})")
        values.append(f"{getattr(card, field)} / 10")
    return [
        {"type": "mrkdwn", "text": "\n".join(labels)},
        {"type": "mrkdwn", "text": "\n".join(values)},
    ]


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _section(text: str) -> dict:
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def _link(url: str) -> str:
    return f"<{url}>"


def _quote_lines(quote: CardQuote, number: int | None) -> list[str]:
    tag = f" {number}" if number else ""
    lines = []
    if quote.meaning:
        lines.append(f"What it shows{tag}: {_esc(quote.meaning)}")
    lines.append(f"Quote{tag}:")
    lines.append(f"> {_esc(quote.text)}")
    return lines


def _evidence_section(card: LeadCard) -> list[dict]:
    head = ":mag: *Post evidence*"
    if card.unpaired_means:
        head += f"\nWhat it shows (overall): {_esc(card.unpaired_means)}"
    blocks: list[dict] = [{"type": "divider"}, _section(head)]

    for i, item in enumerate(card.evidence, start=1):
        lines = [
            f"*{i}.*",
            f"Author: {_esc(item.author) or '-'}",
            f"Author headline: {_esc(item.role) or '-'}",
            f"Posted: {item.when or '-'}",
            f"Post link: {_link(item.url)}",
        ]
        numbered = len(item.quotes) > 1
        for n, quote in enumerate(item.quotes, start=1):
            lines.extend(_quote_lines(quote, n if numbered else None))
        blocks.append(_section("\n".join(lines)))

    if card.unplaced_quotes:
        lines = ["*Other quotes* (could not be matched to a post above)"]
        numbered = len(card.unplaced_quotes) > 1
        for n, quote in enumerate(card.unplaced_quotes, start=1):
            lines.extend(_quote_lines(quote, n if numbered else None))
        blocks.append(_section("\n".join(lines)))
    return blocks


RELATION_TEXT = {
    CardRelation.OWN_PAGE: "posted from this company's own page",
    CardRelation.OTHER_PAGE: "posted by another organisation, not this company; still worth reaching",
    CardRelation.MEMBER: "works at this company",
    CardRelation.NOT_LOOKED_UP: "headline names this company; current job not verified yet",
    CardRelation.LEFT: "headline names this company, but they no longer work there",
    CardRelation.NOT_MEMBER: "not from this company, only mentioned it in a post; still worth reaching",
    CardRelation.UNCLEAR: "unclear whether the author is from this company; still worth reaching",
}

EMAIL_STATUS_TEXT = {
    "risky": "delivery not certain",
    "valid": "deliverable, verified by the provider",
}


def _email_lines(email: CardEmail, number: int) -> list[str]:
    lines = [f"*{number}.*", f"Address: {_esc(email.value)}"]

    if email.source is ContactSource.WEBSITE:
        page = f" ({_link(email.source_url)})" if email.source_url else ""
        lines.append(f"Source: company homepage{page}")
        lines.append("Reliability: published on the company website, not verified separately")
        return lines

    whose = f"{_esc(email.person_name)}'s " if email.person_name else ""
    link = f" ({_link(email.source_url)})" if email.source_url else ""
    lines.append(f"Source: {whose}LinkedIn profile{link}")
    if email.other_company:
        lines.append(f"Note: this is their address at {_esc(email.other_company)}, not at this company")
    if email.email_status:
        known = EMAIL_STATUS_TEXT.get(email.email_status)
        raw = _esc(email.email_status)
        status = f"{known} (provider says {raw})" if known else f'provider says "{raw}"'
        lines.append(f"Deliverability: {status}")
    if email.catch_all:
        lines.append(
            "Can it be verified upfront: no. The domain accepts mail for any address and never bounces, so "
            "nothing confirms this mailbox is in use"
        )
    if email.found_in_google:
        lines.append("Seen in public: appears in Google search results")
    if email.quality_score is not None:
        lines.append(f"Quality score: {email.quality_score} / 100 (scored by the email provider)")
    return lines


def _person_lines(person: CardPerson, number: int) -> list[str]:
    lines = [
        f"*{number}.*",
        f"Name: {_esc(person.name)}",
        f"Relation to this company: {RELATION_TEXT[person.relation]}",
    ]
    if person.relation is CardRelation.MEMBER and person.position:
        lines.append(f"Position: {_esc(person.position)}")
    if person.relation is CardRelation.LEFT and person.current_company:
        lines.append(f"Currently at: {_esc(person.current_company)}")
    is_page = person.relation in (CardRelation.OWN_PAGE, CardRelation.OTHER_PAGE)
    lines.append(f"{'LinkedIn company page' if is_page else 'LinkedIn profile'}: {_link(person.profile_url)}")
    if person.post_url:
        lines.append(f"Related post: {_link(person.post_url)}")
    return lines


def _contact_blocks(contacts: CardContacts) -> list[dict]:
    blocks: list[dict] = [{"type": "divider"}, _section(":telephone_receiver: *Contacts*")]

    lines = ["*Email*"]
    if contacts.emails:
        for n, email in enumerate(contacts.emails, start=1):
            lines.extend(_email_lines(email, n))
    else:
        lines.append("None found yet")
    blocks.append(_section("\n".join(lines)))

    sites = []
    if contacts.website_url:
        sites.append(f"Website: {_link(contacts.website_url)}")
    if contacts.company_page_url:
        sites.append(f"LinkedIn company page: {_link(contacts.company_page_url)}")
    if sites:
        blocks.append(_section("\n".join(["*Web*", *sites])))

    if contacts.people:
        lines = ["*People*"]
        for n, person in enumerate(contacts.people, start=1):
            lines.extend(_person_lines(person, n))
        blocks.append(_section("\n".join(lines)))
    return blocks


def _profile_block(profile: CompanyProfile | None) -> list[dict]:
    if profile is None:
        return []
    lines = []
    if profile.employee_count is not None and profile.employee_count_range:
        band = _esc(profile.employee_count_range)
        lines.append(f"Headcount: {profile.employee_count} (self-reported size band {band})")
    elif profile.employee_count is not None:
        lines.append(f"Headcount: {profile.employee_count}")
    elif profile.employee_count_range:
        lines.append(f"Headcount: size band {_esc(profile.employee_count_range)}")
    if profile.founded_year:
        lines.append(f"Founded: {profile.founded_year}")
    if profile.location:
        lines.append(f"Headquarters: {_esc(profile.location)}")
    if profile.industries:
        lines.append(f"Industry: {_esc(', '.join(profile.industries))}")
    if not lines:
        return []
    return [{"type": "divider"}, _section("\n".join([":information_source: *Company profile*", *lines]))]


def lead_message(card: LeadCard, *, band: str, run_id: int, weights: dict[str, int]) -> dict:
    """One lead as one message: the arguments for chat.postMessage."""
    blocks: list[dict] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": OUTER_RULE}},
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"{COMPANY_MARK} {card.display_name}"},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*{BAND_LABELS[band]}*        *{card.score} / 100*",
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": ":bar_chart: *Score breakdown*"},
            "fields": _score_table(card, weights),
        },
    ]

    blocks.extend(_profile_block(card.contacts.profile))

    if card.analysis:
        blocks.append({"type": "divider"})
        analysis = "\n".join(_analysis_lines(card.analysis))
        blocks.append(_section(f":brain: *Score analysis*\n{analysis}"))

    if card.evidence or card.unplaced_quotes or card.unpaired_means:
        blocks.extend(_evidence_section(card))

    blocks.extend(_contact_blocks(card.contacts))

    payload = json.dumps({"lead_id": card.lead_id, "run_id": run_id}, separators=(",", ":"))
    blocks.append({"type": "divider"})
    blocks.append(
        {
            "type": "actions",
            "block_id": f"{LEAD_BLOCK_PREFIX}{card.lead_id}:run:{run_id}",
            "elements": [
                {
                    "type": "button",
                    "action_id": ACTION_APPROVE,
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "Contact"},
                    "value": payload,
                },
                {
                    "type": "button",
                    "action_id": ACTION_SKIP,
                    "text": {"type": "plain_text", "text": "Not this time"},
                    "value": payload,
                },
                {
                    "type": "button",
                    "action_id": ACTION_REJECT,
                    "style": "danger",
                    "text": {"type": "plain_text", "text": "Do not contact"},
                    "value": payload,
                },
            ],
        }
    )
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": OUTER_RULE}})

    return {
        "attachments": [
            {
                "color": BAND_COLORS[band],
                "fallback": f"{BAND_LABELS[band]} score {card.score} {card.display_name}",
                "blocks": blocks,
            }
        ]
    }


def _verdict_line(analysis: str) -> str:
    lines = _analysis_lines(analysis)
    if not lines:
        return ""
    for line in lines:
        if line.startswith("Verdict"):
            return line
    return lines[0]


_ANALYSIS_BREAK = re.compile(r"(?:\s+|(?<=[.!?]))(?=(?:Category|Event|Seniority|Volume|Verdict):)")


def _analysis_lines(analysis: str) -> list[str]:
    text = _ANALYSIS_BREAK.sub("\n", analysis)
    return [line.strip() for line in text.splitlines() if line.strip()]


def _baseline_blocks(digest: Digest) -> list[dict]:
    if not digest.review_samples:
        return []

    blocks: list[dict] = [
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    ":triangular_ruler: *Scoring baseline*\n"
                    f"{digest.review_total} leads scored {digest.review_score_range}, "
                    f"{len(digest.review_samples)} sampled. "
                    'These are not for outreach. They help decide where the "worth contacting" line should '
                    "sit."
                ),
            },
        },
    ]

    for card in digest.review_samples:
        line = f"*{card.score} / 100*    *{card.display_name}*"
        verdict = _verdict_line(card.analysis)
        if verdict:
            line += f"\n{verdict}"
        if card.evidence:
            line += f"\n{card.evidence[0].url}"
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": line}})

    return blocks


def summary_message(
    digest: Digest, *, run_id: int, company_count: int, origin: str | None, failed: bool = False
) -> dict:
    """The summary message of a digest."""
    pushed = f"{digest.pushed_count}"
    if digest.pushed_count:
        pushed += f" (A {len(digest.a)}, B {len(digest.b)}"
        if digest.c:
            pushed += f", C below the line {len(digest.c)}"
        pushed += ")"

    tally = [
        {"type": "mrkdwn", "text": "*Companies analysed*"},
        {"type": "mrkdwn", "text": f"{company_count}"},
        {"type": "mrkdwn", "text": "*Pushed*"},
        {"type": "mrkdwn", "text": pushed},
        {"type": "mrkdwn", "text": "*Held back by quota*"},
        {"type": "mrkdwn", "text": f"{digest.held_back_count}"},
        {"type": "mrkdwn", "text": "*Baseline samples*"},
        {"type": "mrkdwn", "text": f"{digest.review_total}"},
    ]

    blocks: list[dict] = [
        {"type": "header", "text": {"type": "plain_text", "text": f"{SUMMARY_MARK} Lead report"}},
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"Run {run_id}"},
        },
    ]

    if origin:
        blocks.append(
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"From <{origin}|this conversation>"}],
            }
        )
    blocks.append({"type": "section", "fields": tally})

    if failed:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "*Every harvest in this run failed, so there are no leads.*\n"
                        'This is not "no qualified leads today": no data came back. '
                        "Check the journal for the error of each query."
                    ),
                },
            }
        )
    elif not digest.qualified_count and digest.c:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "*No lead in this run cleared the line.* The cards below are all below it (grey, "
                        "band C); "
                        "they are shown so you can see what this run found."
                    ),
                },
            }
        )
    elif not digest.pushed_count:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "*No lead in this run cleared the line.* That is a valid result, not a fault: "
                        "the quota is a ceiling, not a floor, and nothing is padded to fill it.\n"
                        "If several runs in a row look like this, the queries or the ICP need adjusting."
                    ),
                },
            }
        )

    blocks.extend(_baseline_blocks(digest))

    return {
        "attachments": [
            {
                "color": SUMMARY_COLOR,
                "fallback": f"Lead report run {run_id}, {digest.pushed_count} pushed",
                "blocks": blocks,
            }
        ]
    }
