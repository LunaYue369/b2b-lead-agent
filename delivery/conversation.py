"""Pure helpers shared by the Slack conversation graphs: read a message, decide how to handle it."""

from __future__ import annotations

from dataclasses import dataclass

from delivery.cards import LEAD_BLOCK_PREFIX

IGNORE = "ignore"
START = "start"
RESUME = "resume"
RETRY = "retry"
FINISHED = "finished"
OTHER_THREAD = "other_thread"
EDITED = "edited"

NO_CONVERSATION = "none"
WAITING = "waiting"
FAILED = "failed"
ENDED = "ended"

_HUMAN_SUBTYPES = frozenset({"thread_broadcast", "file_share"})

OTHER_THREAD_TEXT = (
    "This thread is not one of my conversations. To look for companies, @ me in the channel and I will "
    "start a new one."
)
EDITED_TEXT = (
    "I do not re-read edited messages, so the edit does not count and I am continuing from what you "
    "originally wrote. "
    "To add or correct something, send another message in this thread; to start over, @ me in the channel "
    "again."
)
BUSY_TEXT = "I am still working on your previous message. Wait for my reply, then send the next one."
ALREADY_STARTED_TEXT = "There is already a conversation under this card. Just continue in this thread."


def text_reply(text: str) -> dict:
    """One sentence as chat.postMessage arguments."""
    return {"text": text}


def thread_id_of(channel: str, root_ts: str, *, prefix: str) -> str:
    """The checkpointer key of one Slack thread within one graph."""
    return f"{prefix}:{channel}:{root_ts}"


@dataclass(frozen=True)
class Inbound:
    """One message from a person, parsed."""

    channel: str
    ts: str
    thread_ts: str
    user: str
    text: str
    mentioned: bool
    edited_ts: str

    @property
    def root_ts(self) -> str:
        return self.thread_ts or self.ts

    @property
    def thread_id(self) -> str:
        return thread_id_of(self.channel, self.root_ts, prefix="slack")

    @property
    def dedup_key(self) -> tuple[str, str, str]:
        return (self.channel, self.ts, self.edited_ts)


def parse_message(event: dict, bot_user_id: str) -> Inbound | None:
    """Parse a Slack message event; None when it is not a person talking to us."""
    subtype = event.get("subtype")
    if subtype == "message_changed":
        return _parse_edit(event, bot_user_id)
    if subtype is not None and subtype not in _HUMAN_SUBTYPES:
        return None
    return _read(event, event.get("channel") or "", bot_user_id, edited_ts="")


def _parse_edit(event: dict, bot_user_id: str) -> Inbound | None:
    message = event.get("message") or {}
    edited = message.get("edited") or {}
    previous = event.get("previous_message") or {}
    if not edited.get("ts") or message.get("text") == previous.get("text"):
        return None
    return _read(message, event.get("channel") or "", bot_user_id, edited_ts=edited["ts"])


def _read(message: dict, channel: str, bot_user_id: str, *, edited_ts: str) -> Inbound | None:
    user = message.get("user") or ""
    if message.get("bot_id") or not user or not channel or user == bot_user_id:
        return None

    raw = message.get("text") or ""
    mention = f"<@{bot_user_id}>"
    mentioned = mention in raw

    text = raw.replace(mention, "").strip()
    if not text:
        return None

    return Inbound(
        channel=channel,
        ts=message.get("ts") or "",
        thread_ts=message.get("thread_ts") or "",
        user=user,
        text=text,
        mentioned=mentioned,
        edited_ts=edited_ts,
    )


def needs_lookup(inbound: Inbound) -> bool:
    """Whether this thread's state must be read from the checkpointer."""
    return bool(inbound.thread_ts)


def needs_card_check(inbound: Inbound, status: str) -> bool:
    """Whether the thread's first message must be read to see if it is a lead card."""
    return (
        bool(inbound.thread_ts) and status == NO_CONVERSATION and inbound.mentioned and not inbound.edited_ts
    )


def lead_card_id(message: dict, bot_user_id: str) -> int | None:
    """The lead id if this message is a lead card posted by the bot, else None."""
    if message.get("user") != bot_user_id:
        return None
    blocks = list(message.get("blocks") or [])
    for attachment in message.get("attachments") or []:
        blocks.extend(attachment.get("blocks") or [])
    for block in blocks:
        block_id = str(block.get("block_id") or "")
        if not block_id.startswith(LEAD_BLOCK_PREFIX):
            continue
        middle = block_id[len(LEAD_BLOCK_PREFIX) :].split(":")[0]
        return int(middle) if middle.isdigit() else None
    return None


def decide(inbound: Inbound, status: str, *, root_is_card: bool) -> str:
    """Decide how an inbound message is handled: one of seven outcomes."""
    if inbound.edited_ts:
        if status != NO_CONVERSATION or inbound.mentioned:
            return EDITED
        return IGNORE

    if not inbound.thread_ts:
        return START if inbound.mentioned else IGNORE

    if status == WAITING:
        return RESUME
    if status == FAILED:
        return RETRY
    if status == ENDED:
        return FINISHED
    if status != NO_CONVERSATION:
        raise ValueError(f"unknown conversation status: {status!r}")

    if not inbound.mentioned:
        return IGNORE
    return START if root_is_card else OTHER_THREAD
