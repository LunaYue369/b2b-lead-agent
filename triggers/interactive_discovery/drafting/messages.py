"""What the drafting graph says in the thread. All pure functions."""

from __future__ import annotations

from delivery.conversation import text_reply
from triggers.interactive_discovery.drafting.planner import (
    APPROVED,
    DROPPED,
    FORM_TEXT,
    PLANNED,
    REWRITE,
    WRITTEN,
    Plan,
    PlanSlot,
    evidence_line,
    form_text,
    plan_from_state,
    recipient_text,
    selling_point_text,
)

FINISHED_TEXT = "This drafting round is finished. To write more, @ me in this thread and say what to write."

CANCELLED_TEXT = "OK, nothing more this round. To write again, @ me in this thread and say what to write."

_PLAN_HINT = (
    'To change something just say so, for example "send draft 2 to no. 3", "make draft 1 a LinkedIn '
    'message" or "add an article". '
    'Reply "go ahead" when it looks right, or "never mind" to stop.'
)

_DRAFTS_HINT = (
    'To change something just say so, for example "make draft 1 shorter", "drop draft 2", "make draft 3 a '
    'LinkedIn message" or "add an email to 1-2". '
    'Reply "all good" when you are happy with them, or "never mind" to stop.'
)

_QUESTION_KINDS = ("drafting_request", "drafting_plan", "drafting_write")


def render_interrupt(payload: dict) -> dict:
    """Turn the value of an interrupt into the message posted to the thread."""
    if payload.get("kind") in _QUESTION_KINDS:
        return text_reply(payload["question"])
    raise ValueError(f"unknown interrupt: {payload!r}")


def _slot_mark(slot: PlanSlot, drafts: dict) -> str:
    if not any(e["version"] for e in drafts.values()):
        return ""
    entry = drafts[str(slot.number)]
    if entry["status"] == APPROVED:
        return _APPROVED_MARK
    if entry["status"] == REWRITE:
        return " (plan unchanged, text revised as you asked)"
    if entry["status"] == PLANNED:
        return " (plan changed)" if entry["version"] else " (new)"
    return ""


_APPROVED_MARK = " (final, untouched)"


def round_lines(plan: Plan, lead: dict, knowledge: dict, drafts: dict | None = None) -> list[str]:
    """The drafts of this round and how each will be written, as lines for a person."""
    evidence = {e["signal_id"]: e for e in knowledge["evidence"]}
    drafts = drafts or {}
    lines: list[str] = []
    for slot in plan.slots:
        status = _slot_mark(slot, drafts)
        if status == _APPROVED_MARK:
            lines.append(f"Draft {slot.number}{status}: {form_text(slot)} → {recipient_text(slot, lead)}")
            continue
        mark = " (added by me)" if not slot.user_words else ""
        decided = " (format chosen by me)" if slot.ai_decides and slot.user_words else ""
        lines.append(
            f"Draft {slot.number}{mark}{status}: {form_text(slot)}{decided} → {recipient_text(slot, lead)}"
        )
        if slot.ai_decides and slot.user_words:
            lines.append(f'  You said: "{slot.user_words}"')
        if slot.emphasis:
            lines.append(f"  Emphasis (yours): {'; '.join(slot.emphasis)}")
        lines.append(
            f"  Selling points (my pick): {'; '.join(selling_point_text(k) for k in slot.selling_points)}"
        )
        if slot.opening:
            lines.append(f"  Opening cites: {evidence_line(evidence[slot.opening], short=True)}")
        else:
            lines.append("  Opening cites no post")
        if slot.reason:
            lines.append(f"  Why: {slot.reason}")
        lines.extend(f"  {note}" for note in slot.notes)

    gone = sorted(int(k) for k, e in drafts.items() if e["status"] == DROPPED)
    if gone:
        lines.append(f"Dropped: {', '.join(f'draft {n}' for n in gone)}")
    lines.append(f"Language: {plan.language}")
    lines.append(f"Tone: {plan.tone}")
    if plan.unsupported:
        lines.append(
            f"Cannot do: {'; '.join(plan.unsupported)} (drafts are written, not sent; you copy and send "
            "them yourself)"
        )
    if plan.notes:
        lines.append("Notes:")
        lines.extend(f"- {note}" for note in plan.notes)
    return lines


def plan_text(values: dict) -> str:
    """The plan of this round as one message: opening line, the drafts, how to answer."""
    plan = plan_from_state(values["plan"])
    drafts = values["drafts"]
    body = "\n".join(round_lines(plan, values["lead"], values["knowledge"], drafts))
    name = values["lead"]["display_name"]
    count = len(plan.slots)
    if any(e["version"] for e in drafts.values()):
        head = "Updated. The plan for this round:"
    elif plan.ai_plans_all:
        head = f"You did not say what to write, so I planned these {count}:"
    else:
        head = f"OK, {count} for {name}:"
    return f"{head}\n{body}\n\n{_PLAN_HINT}"


def render_ended(values: dict) -> dict:
    """The message posted when the graph reaches END."""
    decision = values["decision"]
    if decision == "cancel":
        return text_reply(CANCELLED_TEXT)
    if decision == "done":
        plan = plan_from_state(values["plan"])
        drafts = values["drafts"]
        final = [slot for slot in plan.slots if drafts[str(slot.number)]["status"] == APPROVED]
        lines = [f"{len(final)} final:"]
        lines += [
            f"Draft {slot.number} {FORM_TEXT[slot.form]} → {_short_name(slot, values['lead'])}"
            f" (version {drafts[str(slot.number)]['version']})"
            for slot in final
        ]
        lines.append(
            "The full texts are in the messages above; copy and send them. To write more, @ me in this "
            "thread."
        )
        return text_reply("\n".join(lines))
    raise ValueError(f"reached END with decision {decision!r}, only cancel / done are valid")


def _short_name(slot: PlanSlot, lead: dict) -> str:
    return slot.recipient["name"] if slot.recipient is not None else lead["display_name"]


def drafts_summary(values: dict) -> str:
    """A one-line summary of a review stop for the message history, without the texts."""
    plan = {slot.number: slot for slot in plan_from_state(values["plan"]).slots}
    drafts = values["drafts"]
    if values["written_now"]:
        parts = [
            f"draft {n} {FORM_TEXT[plan[n].form]}→{_short_name(plan[n], values['lead'])} "
            f"v{drafts[str(n)]['version']}"
            for n in values["written_now"]
        ]
        return "[drafts] " + " / ".join(parts)
    waiting = sorted(int(k) for k, e in drafts.items() if e["status"] == WRITTEN)
    return "[drafts] waiting for you on: " + ", ".join(f"draft {n}" for n in waiting)


def drafts_text(values: dict) -> str:
    """The review message: every draft just written in full, an overview, how to answer."""
    plan = {slot.number: slot for slot in plan_from_state(values["plan"]).slots}
    drafts = values["drafts"]
    lead = values["lead"]
    blocks: list[str] = [values["notice"]] if values["notice"] else []
    for n in values["written_now"]:
        slot, entry = plan[n], drafts[str(n)]
        head = f"Draft {n} · {form_text(slot)} → {recipient_text(slot, lead)} · version {entry['version']}"
        block = f"{head}\n{entry['text']}"
        if entry["problems"]:
            block += "\nNote: this failed the automatic checks, look before sending: " + "; ".join(
                entry["problems"]
            )
        blocks.append(block)
    waiting = sorted(
        int(k) for k, e in drafts.items() if e["status"] == WRITTEN and int(k) not in values["written_now"]
    )
    if not values["written_now"] and waiting:
        blocks.append(
            "Still waiting for you on: " + ", ".join(f"draft {n}" for n in waiting) + " (texts are above)."
        )
    elif not values["written_now"]:
        blocks.append("Nothing left to write this round.")
    overview = []
    for label, status in (("Final:", APPROVED), ("Dropped:", DROPPED)):
        numbers = sorted(int(k) for k, e in drafts.items() if e["status"] == status)
        if numbers:
            overview.append(f"{label} " + ", ".join(f"draft {n}" for n in numbers))
    if values["written_now"] and waiting:
        overview.append("Waiting for you: " + ", ".join(f"draft {n}" for n in waiting))
    if overview:
        blocks.append("Overview: " + "; ".join(overview))
    blocks.append(_DRAFTS_HINT)
    return "\n\n".join(blocks)
