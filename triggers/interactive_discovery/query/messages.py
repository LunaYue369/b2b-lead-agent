"""What the lead search graph says in the thread: the plan card, the harvest window line, the closing line.
All pure.
"""

from __future__ import annotations

from delivery.cards import OUTER_RULE
from delivery.conversation import text_reply
from models import POSTED_WITHIN_TEXT

FINISHED_TEXT = (
    "This conversation is finished. To look for another batch, @ me in the channel and I will start a new "
    "one."
)
CANCELLED_TEXT = "OK, not running it. To search again, @ me in the channel."

PLAN_COLOR = "#7b5ea7"
PLAN_MARK = ":memo:"

_SECTION_LIMIT = 2900


def render_interrupt(payload: dict) -> dict:
    """Turn the value of an interrupt into the message posted to the thread."""
    if payload.get("kind") == "clarify":
        return text_reply(payload["question"])
    return plan_message(payload["plan"])


def _usd(amount: float) -> str:
    return f"${amount:.2f}"


def _chunks(text: str, limit: int = _SECTION_LIMIT) -> list[str]:
    out: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                out.append(current)
                current = ""
            out.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            out.append(current)
            current = line
        else:
            current = candidate
    if current:
        out.append(current)
    return out


def _window_parts(plan: dict) -> tuple[str, str]:
    said = plan["time_said"]
    since = plan["posted_since"]
    if since:
        shown = since if "T" not in since else since[:16].replace("T", " ") + " UTC"
        return f"posts since {shown}", f'you said "{said}"'
    limit = plan["posted_limit"]
    if plan["time_understood"]:
        return POSTED_WITHIN_TEXT[limit], f'you said "{said}"'
    why = f'could not convert "{said}"' if said else "no time range given"
    return POSTED_WITHIN_TEXT[limit], f"{limit}; {why}, using the default"


def window_text(plan: dict) -> str:
    """The harvest window as plain text, for the conversation record."""
    shown, note = _window_parts(plan)
    return f"{shown} ({note})"


def _window_field(plan: dict) -> str:
    shown, note = _window_parts(plan)
    return f"*{shown}* ({note})"


def plan_message(plan: dict) -> dict:
    """One plan version as a card: the arguments for chat.postMessage."""
    queries = plan["queries"]
    cost = _usd(plan["estimated_cost_usd"])

    blocks: list[dict] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": OUTER_RULE}},
        {"type": "header", "text": {"type": "plain_text", "text": f"{PLAN_MARK} Plan v{plan['version']}"}},
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": "*Queries*"},
                {"type": "mrkdwn", "text": f"{len(queries)}"},
                {"type": "mrkdwn", "text": "*Estimated cost*"},
                {"type": "mrkdwn", "text": cost},
                {"type": "mrkdwn", "text": "*Post age*"},
                {"type": "mrkdwn", "text": _window_field(plan)},
            ],
        },
    ]

    if queries:
        listed = "\n".join(f"`{item['text']}`" for item in queries)
        blocks.append({"type": "divider"})
        for i, part in enumerate(_chunks(listed)):
            head = ":mag: *Searches to run*\n" if i == 0 else ""
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": head + part}})

    blocks.append({"type": "divider"})
    for i, part in enumerate(_chunks(plan["assumptions"])):
        head = ":clipboard: *Assumptions behind this plan*\n" if i == 0 else ""
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": head + part}})

    how_to_reply = (
        ':point_right: Reply "run" to start harvesting (this step costs money), send changes and I will '
        'draft a new version, or reply "never mind" to stop.'
    )
    blocks.append({"type": "divider"})
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": how_to_reply}})
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": OUTER_RULE}})

    return {
        "attachments": [
            {
                "color": PLAN_COLOR,
                "fallback": f"Plan v{plan['version']}, {len(queries)} queries, estimated {cost}",
                "blocks": blocks,
            }
        ]
    }


def render_ended(values: dict) -> dict:
    """The message posted when the graph reaches END."""
    if values.get("decision") == "cancel":
        return text_reply(CANCELLED_TEXT)
    return text_reply(values["messages"][-1].removeprefix("AI: "))
