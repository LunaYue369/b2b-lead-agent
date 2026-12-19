"""The write_draft step: write one draft, check it in code, rewrite with the findings if it fails."""

from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from triggers.interactive_discovery.drafting.planner import (
    ARTICLE,
    EMAIL,
    FORM_TEXT,
    INSIDERS,
    LINKEDIN_NOTE,
    REWRITE,
    WRITTEN,
    Plan,
    PlanSlot,
    company_line,
    evidence_line,
    listed_people,
    person_line,
    selling_point_text,
)
from triggers.interactive_discovery.drafting.prompts import WRITE_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "drafting.yaml"

_FAKE_COINCIDENCE = (
    "your post",
    "your recent post",
    "your linkedin post",
    "you posted",
    "you shared",
    "saw your",
    "noticed your post",
    "read your post",
    "你发的",
    "看到你",
    "刷到你",
)

_INTERNAL_FACT_FIELDS = ("why_it_matters", "source")

_NUMBER = re.compile(r"\d[\d,.]*\d|\d")


@dataclass(frozen=True)
class WriteConfig:
    """The write section of config/drafting.yaml."""

    model: str
    max_tokens: int
    temperature: float
    request_timeout_seconds: float
    max_retries: int
    note_limit: int


def load_write_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> WriteConfig:
    """Read the write section of config/drafting.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["write"]
    return WriteConfig(
        model=str(raw["model"]),
        max_tokens=int(raw["max_tokens"]),
        temperature=float(raw["temperature"]),
        request_timeout_seconds=float(raw["request_timeout_seconds"]),
        max_retries=int(raw["max_retries"]),
        note_limit=int(raw["note_limit"]),
    )


WRITE_SCHEMA: dict[str, Any] = {
    "name": "draft_text",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["subject", "body"],
        "properties": {
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
    },
}


class WriteCallFailed(RuntimeError):
    """No usable answer came back from the writing call."""


def public_fact(entry: Mapping[str, Any]) -> dict[str, Any]:
    """One fact without its internal fields: what the writer may see and what the number check allows."""
    return {k: v for k, v in entry.items() if k not in _INTERNAL_FACT_FIELDS}


def _opening(slot: PlanSlot, knowledge: Mapping[str, Any]) -> dict[str, Any] | None:
    if not slot.opening:
        return None
    return next(e for e in knowledge["evidence"] if e["signal_id"] == slot.opening)


def _is_recipients_own(slot: PlanSlot, evidence: Mapping[str, Any]) -> bool:
    return slot.recipient is not None and evidence["author"] == slot.recipient["name"]


def _brief_text(slot: PlanSlot, plan: Plan, lead: Mapping[str, Any], knowledge: Mapping[str, Any]) -> str:
    if slot.recipient is not None:
        first = slot.recipient["name"].split()[0]
        whom = f"{person_line(slot.recipient)}; greet them by first name, {first}"
    elif slot.form == ARTICLE:
        whom = (
            "nobody in particular; this is an article that applies our selling points to "
            f"{lead['display_name']}"
        )
    else:
        whom = f'{company_line(lead)}; greet them as "{lead["display_name"]} team"'
    lines = [
        f"Format: {FORM_TEXT[slot.form]}",
        f"To: {whom}",
        f"Language: {plan.language}",
        f"Tone: {plan.tone}",
    ]
    if slot.recipient is not None and slot.recipient["relation"] not in INSIDERS:
        lines.append(
            f"Purpose of this draft: this person is not from {lead['display_name']}; they posted about it. "
            "Do not pitch them as a buyer. "
            "First ask whether they can introduce us to whoever owns product or sourcing at "
            f"{lead['display_name']}; "
            "then ask in passing whether they know other brands or teams looking for a manufacturing "
            "partner for this kind of device"
        )
    if slot.emphasis:
        lines.append(f"Emphasis (the user's own words, must be in the draft): {'; '.join(slot.emphasis)}")
    lines.append(
        "Selling points (say nothing about us beyond these; copy numbers exactly; each note is a writing "
        "rule to follow, not text to include):"
    )
    lines.extend(
        f"- {selling_point_text(key)}: {json.dumps(public_fact(knowledge['facts'][key]), ensure_ascii=False)}"
        for key in slot.selling_points
    )
    evidence = _opening(slot, knowledge)
    if evidence is None:
        lines.append("Opening: cite no post")
    else:
        if _is_recipients_own(slot, evidence):
            whose = "the recipient's own words, so you may say you saw their post"
        else:
            whose = (
                "not the recipient's own words; say where the information came from and never pretend to "
                "have seen a post by the recipient"
            )
        text = evidence["text"]
        if evidence["reposted_text"]:
            text += f" (reposting {evidence['reposted_author']}: {evidence['reposted_text']})"
        lines.append(f"Open with this evidence ({whose}): {evidence_line(evidence)}: {text}")
    profile = knowledge["profile"]
    lines += [
        f"Company: {lead['display_name']}",
        "Profile: " + (json.dumps(profile, ensure_ascii=False) if profile else "(not fetched)"),
        f"Why we are contacting them: {knowledge['assessment']['analysis']}",
    ]
    if knowledge["avoid"]:
        lines.append("Do not write like this:")
        lines.extend(f"- {note['statement']}" for note in knowledge["avoid"])
    return "\n".join(lines)


def build_write_messages(
    slot: PlanSlot,
    plan: Plan,
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    *,
    previous_text: str,
    feedback: str,
    problems: Sequence[str],
) -> list[dict[str, str]]:
    """Build the messages for the writing call."""
    messages = [
        {"role": "system", "content": WRITE_SYSTEM},
        {"role": "user", "content": _brief_text(slot, plan, lead, knowledge)},
    ]
    if previous_text:
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Previous version:\n{previous_text}\n\nThe user's feedback: {feedback}\n\nRevise the "
                    "previous version and change only what they asked for."
                ),
            }
        )
    elif feedback:
        messages.append(
            {"role": "user", "content": f"The user's instructions for this draft (follow them): {feedback}"}
        )
    if problems:
        listed = "\n".join(f"- {p}" for p in problems)
        messages.append(
            {
                "role": "user",
                "content": f"The last attempt failed these checks; fix them in the rewrite:\n{listed}",
            }
        )
    return messages


def compose_text(form: str, subject: str, body: str) -> str:
    """Join subject and body into the text stored in the ledger and shown to the user."""
    if form == EMAIL:
        return f"Subject: {subject}\n\n{body}"
    if form == ARTICLE and subject:
        return f"{subject}\n\n{body}"
    return body


def _numbers(text: str) -> set[str]:
    return {match.replace(",", "").rstrip(".") for match in _NUMBER.findall(text)}


def check_draft(
    slot: PlanSlot,
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    subject: str,
    body: str,
    *,
    note_limit: int,
) -> list[str]:
    """Code checks on a draft. Returns the failed checks as sentences for the model; [] means clean."""
    problems: list[str] = []
    text = f"{subject}\n{body}"
    if not body.strip():
        return ["the body is empty"]
    if slot.form == EMAIL and not subject.strip():
        problems.append("an email needs a subject")

    facts = {k: public_fact(v) for k, v in knowledge["facts"].items() if not k.startswith("_")}
    sources = [json.dumps(facts, ensure_ascii=False), json.dumps(knowledge["profile"])]
    sources.append(knowledge["assessment"]["analysis"])
    sources.extend(knowledge["assessment"]["quotes"])
    for e in knowledge["evidence"]:
        sources += [e["text"], e["reposted_text"] or "", e["when"], e["author"], e["role"]]
    sources.extend(slot.emphasis)
    sources += [lead["display_name"], slot.address or ""]
    sources += [f"{p['name']} {p['position'] or ''}" for p in lead["people"]]
    allowed = set().union(*(_numbers(s) for s in sources))
    unknown = sorted(_numbers(text) - allowed)
    if unknown:
        problems.append(
            f"the numbers {', '.join(unknown)} appear in neither facts.json, the evidence nor the company "
            "profile and must not be used"
        )

    if slot.form == LINKEDIN_NOTE and len(body) > note_limit:
        problems.append(
            f"the connection note is {len(body)} characters, over the limit of {note_limit}; shorten it"
        )

    evidence = _opening(slot, knowledge)
    if evidence is not None and not _is_recipients_own(slot, evidence):
        lowered = body.casefold()
        found = [p for p in _FAKE_COINCIDENCE if p in lowered]
        if found:
            problems.append(
                f"the opening evidence is not the recipient's own post (it is by {evidence['author']}), so "
                f'wording like "{found[0]}" '
                "that pretends to have seen the recipient's post is not allowed; say where the information "
                "came from"
            )

    if slot.form != ARTICLE:
        greeting = next((line for line in body.splitlines() if line.strip()), "").casefold()
        if slot.recipient is not None:
            first = slot.recipient["name"].split()[0].strip(".,").casefold()
            if first not in greeting:
                problems.append(
                    f"the greeting on the first line must address {slot.recipient['name']} (first name "
                    f"{first})"
                )
        else:
            others = [p["name"].split()[0].strip(".,") for p in listed_people(lead)]
            wrong = [name for name in others if name.casefold() in greeting]
            if wrong:
                problems.append(
                    f"this draft is for the team at {lead['display_name']}; the greeting on the first line "
                    f"should not name {wrong[0]}"
                )
    return problems


def _call(client: Any, messages: list[dict[str, str]], config: WriteConfig) -> tuple[str, str]:
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": WRITE_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise WriteCallFailed(f"request failed: {type(err).__name__}: {err}") from err
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise WriteCallFailed(
            f"output cut off at max_tokens={config.max_tokens}; raise write.max_tokens in "
            "config/drafting.yaml"
        )
    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise WriteCallFailed(f"the model refused: {refusal}")
    content = choice.message.content
    if content is None:
        raise WriteCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")
    try:
        payload = json.loads(content)
        return str(payload["subject"]).strip(), str(payload["body"]).strip()
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        raise WriteCallFailed(
            f"the reply is not the expected JSON: {err}. First 200 characters: {content[:200]}"
        ) from err


def write_one(
    client: Any,
    slot: PlanSlot,
    plan: Plan,
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    entry: Mapping[str, Any],
    config: WriteConfig,
) -> dict[str, Any]:
    """Write one draft: model call, code check, rewrite on failure. Returns its new ledger entry. Costs
    money.
    """
    previous_text = entry["text"] if entry["status"] == REWRITE else ""
    problems: list[str] = []
    for attempt in range(config.max_retries + 1):
        messages = build_write_messages(
            slot,
            plan,
            lead,
            knowledge,
            previous_text=previous_text,
            feedback=entry["feedback"],
            problems=problems,
        )
        subject, body = _call(client, messages, config)
        problems = check_draft(slot, lead, knowledge, subject, body, note_limit=config.note_limit)
        if not problems:
            break
        print(f"[write] draft {slot.number} attempt {attempt + 1} failed the checks: {problems}")
    return {
        **entry,
        "status": WRITTEN,
        "version": entry["version"] + 1,
        "plan_version": slot.plan_version,
        "text": compose_text(slot.form, subject, body),
        "feedback": "",
        "problems": problems,
    }
