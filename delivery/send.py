"""Posts the built digest to Slack. The only place that calls the Slack API for it."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from delivery.cards import Digest, lead_message, summary_message

DEFAULT_RETRY_AFTER = 2.0

BETWEEN_MESSAGES_SECONDS = 1.1


def build_client() -> Any:
    """Create a Slack client."""
    import os

    from slack_sdk import WebClient

    from persistence.db import _load_env_file

    token = os.environ.get("SLACK_BOT_TOKEN") or _load_env_file().get("SLACK_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "SLACK_BOT_TOKEN not found: set the environment variable or put it in .env at the repo root"
        )
    return WebClient(token=token)


def read_channel() -> str:
    """Read which channel to post to."""
    import os

    from persistence.db import _load_env_file

    channel = os.environ.get("SLACK_LEADS_CHANNEL") or _load_env_file().get("SLACK_LEADS_CHANNEL")
    if not channel:
        raise RuntimeError(
            "SLACK_LEADS_CHANNEL not found: it must be the channel id (starts with C), not the channel name"
        )
    return channel


def permalink(client: Any, channel: str, ts: str) -> str | None:
    """The link to a message, or None."""
    from slack_sdk.errors import SlackApiError

    try:
        return client.chat_getPermalink(channel=channel, message_ts=ts)["permalink"]
    except SlackApiError as err:
        print(f"[slack] cannot get a permalink for {channel}/{ts}: {err.response.get('error', 'unknown')}")
        return None


@dataclass
class PushResult:
    """The tally after a digest was posted."""

    summary_ts: str | None = None
    posted: dict[int, str] = field(default_factory=dict)
    failures: dict[int, str] = field(default_factory=dict)

    @property
    def pushed_lead_ids(self) -> list[int]:
        return sorted(self.posted)


def _post(client: Any, channel: str, payload: dict) -> str:
    from slack_sdk.errors import SlackApiError

    try:
        return client.chat_postMessage(channel=channel, **payload)["ts"]
    except SlackApiError as err:
        if err.response.get("error") != "ratelimited":
            raise
        wait = float(err.response.headers.get("Retry-After", DEFAULT_RETRY_AFTER))
        print(f"[slack] rate limited, waiting {wait}s before one retry")
        time.sleep(wait)
        return client.chat_postMessage(channel=channel, **payload)["ts"]


def post_digest(
    client: Any,
    channel: str,
    digest: Digest,
    *,
    run_id: int,
    company_count: int,
    weights: dict[str, int],
    origin: str | None,
    failed: bool = False,
    pause: float = BETWEEN_MESSAGES_SECONDS,
) -> PushResult:
    """Post one digest: the summary, then one message per lead."""
    result = PushResult()

    result.summary_ts = _post(
        client,
        channel,
        summary_message(digest, run_id=run_id, company_count=company_count, origin=origin, failed=failed),
    )

    from slack_sdk.errors import SlackApiError

    for band, cards in (("A", digest.a), ("B", digest.b), ("C", digest.c)):
        for card in cards:
            if pause:
                time.sleep(pause)
            payload = lead_message(card, band=band, run_id=run_id, weights=weights)
            try:
                result.posted[card.lead_id] = _post(client, channel, payload)
            except SlackApiError as err:
                code = err.response.get("error", "unknown")
                result.failures[card.lead_id] = code
                print(f"[slack] lead={card.lead_id} {card.display_name} failed to send: {code}")
            except Exception as err:
                code = type(err).__name__
                result.failures[card.lead_id] = code
                print(f"[slack] lead={card.lead_id} {card.display_name} failed to send: {code} {err}")

    return result
