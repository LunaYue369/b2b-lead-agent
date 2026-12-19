"""Parses Slack button clicks and builds the acknowledgement. No database, no process."""

from __future__ import annotations

import json
from dataclasses import dataclass

from delivery.cards import ACTION_APPROVE, ACTION_REJECT, ACTION_SKIP
from models import FeedbackType

FEEDBACK_BY_ACTION = {
    ACTION_APPROVE: FeedbackType.APPROVE,
    ACTION_SKIP: FeedbackType.SKIP,
    ACTION_REJECT: FeedbackType.REJECT,
}

REJECT_MODAL_CALLBACK = "lead_reject_reason"
REJECT_NOTE_BLOCK = "reject_note_block"
REJECT_NOTE_ACTION = "reject_note_input"


@dataclass(frozen=True)
class ButtonClick:
    """Everything we need from one button click."""

    lead_id: int
    run_id: int
    feedback: FeedbackType
    user_id: str
    channel: str
    message_ts: str
    trigger_id: str


class MalformedClick(ValueError):
    """The payload is missing something we need."""


def parse_click(payload: dict) -> ButtonClick:
    """Read a Slack button payload into a ButtonClick. Pure."""
    actions = payload.get("actions") or []
    if not actions:
        raise MalformedClick("the payload has no actions; the subscribed event type may be wrong")

    action = actions[0]
    action_id = action.get("action_id", "")
    feedback = FEEDBACK_BY_ACTION.get(action_id)
    if feedback is None:
        raise MalformedClick(f"unknown action_id: {action_id!r}")

    raw_value = action.get("value") or ""
    try:
        value = json.loads(raw_value)
        lead_id = int(value["lead_id"])
        run_id = int(value["run_id"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        raise MalformedClick(f"cannot read lead_id and run_id from the button value: {raw_value!r}") from err

    container = payload.get("container") or {}
    channel = container.get("channel_id") or (payload.get("channel") or {}).get("id")
    message_ts = container.get("message_ts") or (payload.get("message") or {}).get("ts")
    if not channel or not message_ts:
        raise MalformedClick("the payload has no channel or message_ts, so the card cannot be updated")

    return ButtonClick(
        lead_id=lead_id,
        run_id=run_id,
        feedback=feedback,
        user_id=(payload.get("user") or {}).get("id", ""),
        channel=channel,
        message_ts=message_ts,
        trigger_id=payload.get("trigger_id", ""),
    )


_DECISION_LABEL = {
    FeedbackType.APPROVE: ":white_check_mark: Noted: contact",
    FeedbackType.SKIP: ":clock3: Noted: not this time",
    FeedbackType.REJECT: ":no_entry: Noted: do not contact",
}


def acknowledged_blocks(blocks: list[dict], click: ButtonClick, *, note: str = "") -> list[dict]:
    """The card after a click: buttons removed, one receipt line added. Pure."""
    if not any(block.get("type") == "actions" for block in blocks):
        return list(blocks)

    line = _DECISION_LABEL[click.feedback]
    if click.user_id:
        line += f"  ·  <@{click.user_id}>"
    if note:
        line += f"\n> {note}"

    out: list[dict] = []
    for block in blocks:
        if block.get("type") == "actions":
            receipt = {"type": "section", "text": {"type": "mrkdwn", "text": line}}
            if block.get("block_id"):
                receipt["block_id"] = block["block_id"]
            out.append(receipt)
            continue
        out.append(block)
    return out


def reject_modal(click: ButtonClick) -> dict:
    """Build the modal that asks why a lead should not be contacted. Pure."""
    return {
        "type": "modal",
        "callback_id": REJECT_MODAL_CALLBACK,
        "private_metadata": json.dumps(
            {
                "lead_id": click.lead_id,
                "run_id": click.run_id,
                "channel": click.channel,
                "message_ts": click.message_ts,
            },
            separators=(",", ":"),
        ),
        "title": {"type": "plain_text", "text": "Do not contact"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            {
                "type": "input",
                "block_id": REJECT_NOTE_BLOCK,
                "optional": True,
                "label": {"type": "plain_text", "text": "Why? (optional)"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": REJECT_NOTE_ACTION,
                    "multiline": True,
                    "placeholder": {
                        "type": "plain_text",
                        "text": "For example: wrong category / too big / a reseller, not a buyer",
                    },
                },
            }
        ],
    }


def parse_reject_submission(payload: dict) -> tuple[ButtonClick, str]:
    """Read a modal submission into (ButtonClick, reason). Pure."""
    view = payload.get("view") or {}
    if view.get("callback_id") != REJECT_MODAL_CALLBACK:
        raise MalformedClick(f"not the reject-reason modal: {view.get('callback_id')!r}")

    try:
        meta = json.loads(view.get("private_metadata") or "")
        lead_id = int(meta["lead_id"])
        run_id = int(meta["run_id"])
        channel = meta["channel"]
        message_ts = meta["message_ts"]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        raise MalformedClick(
            f"cannot read the modal's private_metadata: {view.get('private_metadata')!r}"
        ) from err

    values = (view.get("state") or {}).get("values") or {}
    note = ((values.get(REJECT_NOTE_BLOCK) or {}).get(REJECT_NOTE_ACTION) or {}).get("value")

    click = ButtonClick(
        lead_id=lead_id,
        run_id=run_id,
        feedback=FeedbackType.REJECT,
        user_id=(payload.get("user") or {}).get("id", ""),
        channel=channel,
        message_ts=message_ts,
        trigger_id="",
    )
    return click, (note or "").strip()
