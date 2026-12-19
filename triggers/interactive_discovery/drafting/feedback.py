"""The classify_feedback step: split the user's reply over the drafts, then let code derive the next move."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from triggers.interactive_discovery.drafting.planner import (
    APPROVED,
    DROPPED,
    FORM_TEXT,
    PLANNED,
    REPLAN,
    REWRITE,
    WRITTEN,
    company_line,
    copy_entry,
    person_line,
)
from triggers.interactive_discovery.drafting.prompts import FEEDBACK_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "drafting.yaml"

DECISIONS = ("cancel", "replan", "rewrite", "wait", "done")

VERDICTS = ("approve", "drop", "change")

_STATUS_TEXT = {APPROVED: "final", WRITTEN: "written, waiting for the user", DROPPED: "dropped"}


@dataclass(frozen=True)
class FeedbackConfig:
    """The feedback section of config/drafting.yaml."""

    model: str
    max_tokens: int
    temperature: float
    request_timeout_seconds: float


def load_feedback_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> FeedbackConfig:
    """Read the feedback section of config/drafting.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["feedback"]
    return FeedbackConfig(
        model=str(raw["model"]),
        max_tokens=int(raw["max_tokens"]),
        temperature=float(raw["temperature"]),
        request_timeout_seconds=float(raw["request_timeout_seconds"]),
    )


@dataclass(frozen=True)
class SlotVerdict:
    """The model's verdict on one draft."""

    number: int
    verdict: str
    plan_change: str
    content_change: str


@dataclass(frozen=True)
class FeedbackJudgement:
    """The whole reply, split by the model."""

    cancel: bool
    slots: tuple[SlotVerdict, ...]
    add: tuple[str, ...]
    round_plan_change: str
    round_content_change: str
    reason: str


FEEDBACK_SCHEMA: dict[str, Any] = {
    "name": "draft_feedback",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["cancel", "slots", "add", "round_plan_change", "round_content_change", "reason"],
        "properties": {
            "cancel": {"type": "boolean"},
            "slots": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["number", "verdict", "plan_change", "content_change"],
                    "properties": {
                        "number": {"type": "integer"},
                        "verdict": {"type": "string", "enum": list(VERDICTS)},
                        "plan_change": {"type": "string"},
                        "content_change": {"type": "string"},
                    },
                },
            },
            "add": {"type": "array", "items": {"type": "string"}},
            "round_plan_change": {"type": "string"},
            "round_content_change": {"type": "string"},
            "reason": {"type": "string"},
        },
    },
}


class FeedbackCallFailed(RuntimeError):
    """No usable answer came back; the turn fails and any reply from the user retries it."""


def _draft_rows(drafts: Mapping[str, Any], plan: Mapping[str, Any], lead: Mapping[str, Any]) -> list[dict]:
    slots = {slot["number"]: slot for slot in plan["slots"]}
    rows = []
    for key in sorted(drafts, key=int):
        entry = drafts[key]
        slot = slots.get(int(key)) or entry["slot"]
        if slot is None:
            form, to = "", ""
        else:
            form = FORM_TEXT[slot["form"]]
            to = person_line(slot["recipient"]) if slot["recipient"] is not None else company_line(lead)
        rows.append(
            {
                "number": int(key),
                "form": form,
                "to": to,
                "status": _STATUS_TEXT.get(entry["status"], entry["status"]),
                "version": entry["version"],
            }
        )
    return rows


def build_feedback_messages(
    lines: Sequence[str],
    *,
    feedback: str,
    drafts: Mapping[str, Any],
    plan: Mapping[str, Any],
    lead: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build the two messages for the model: the system prompt and one JSON payload."""
    payload = {
        "draft_feedback": feedback,
        "drafts": _draft_rows(drafts, plan, lead),
        "waiting": sorted(int(k) for k, e in drafts.items() if e["status"] == WRITTEN),
        "conversation": list(lines),
    }
    return [
        {"role": "system", "content": FEEDBACK_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_feedback(payload: Mapping[str, Any], drafts: Mapping[str, Any]) -> FeedbackJudgement:
    """Turn the model's JSON into a FeedbackJudgement; unknown or repeated draft numbers raise."""
    try:
        slots = tuple(
            SlotVerdict(
                number=item["number"],
                verdict=str(item["verdict"]),
                plan_change=str(item["plan_change"]).strip(),
                content_change=str(item["content_change"]).strip(),
            )
            for item in payload["slots"]
        )
        judgement = FeedbackJudgement(
            cancel=bool(payload["cancel"]),
            slots=slots,
            add=tuple(str(a).strip() for a in payload["add"] if str(a).strip()),
            round_plan_change=str(payload["round_plan_change"]).strip(),
            round_content_change=str(payload["round_content_change"]).strip(),
            reason=str(payload["reason"]).strip(),
        )
    except (KeyError, TypeError) as err:
        raise FeedbackCallFailed(
            f"the reply is missing a field: {err}. First 300 characters: {str(payload)[:300]}"
        ) from err
    numbers = [sv.number for sv in judgement.slots]
    for sv in judgement.slots:
        if str(sv.number) not in drafts:
            raise FeedbackCallFailed(
                f"verdict given for draft {sv.number}, but the ledger only has {sorted(drafts, key=int)}"
            )
        if sv.verdict not in VERDICTS:
            raise FeedbackCallFailed(
                f"draft {sv.number} has verdict {sv.verdict!r}, only {VERDICTS} are valid"
            )
    if len(numbers) != len(set(numbers)):
        raise FeedbackCallFailed(f"the same draft was judged twice: {numbers}")
    return judgement


def read_feedback(
    client: Any,
    lines: Sequence[str],
    *,
    feedback: str,
    drafts: Mapping[str, Any],
    plan: Mapping[str, Any],
    lead: Mapping[str, Any],
    config: FeedbackConfig,
) -> FeedbackJudgement:
    """Ask the model to split the reply. Costs money."""
    messages = build_feedback_messages(lines, feedback=feedback, drafts=drafts, plan=plan, lead=lead)
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": FEEDBACK_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise FeedbackCallFailed(f"request failed: {type(err).__name__}: {err}") from err
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise FeedbackCallFailed(
            f"output cut off at max_tokens={config.max_tokens}; raise feedback.max_tokens in "
            "config/drafting.yaml"
        )
    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise FeedbackCallFailed(f"the model refused: {refusal}")
    content = choice.message.content
    if content is None:
        raise FeedbackCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as err:
        raise FeedbackCallFailed(
            f"the reply is not valid JSON: {err}. First 200 characters: {content[:200]}"
        ) from err
    if not isinstance(payload, dict):
        raise FeedbackCallFailed(f"the JSON reply is not an object: {content[:200]}")
    return parse_feedback(payload, drafts)


@dataclass(frozen=True)
class Applied:
    """The result of apply_feedback; all of it goes into state."""

    drafts: dict[str, Any]
    plan: dict[str, Any]
    plan_feedback: str
    verdicts: list[dict[str, Any]]
    decision: str
    written_now: list[int]
    notice: str


def _join(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


def apply_feedback(
    drafts: Mapping[str, Any], plan: Mapping[str, Any], judgement: FeedbackJudgement, *, limit: int
) -> Applied:
    """Apply the verdicts to the ledger and derive the next step. Pure; inputs are not modified."""
    out = {key: copy_entry(entry) for key, entry in drafts.items()}
    slots = [dict(slot) for slot in plan["slots"]]
    verdicts: dict[int, dict[str, Any]] = {}
    plan_lines: list[str] = []
    shown_again: list[int] = []
    notices: list[str] = []

    def record(number: int, verdict: str, feedback: str) -> None:
        if out[str(number)]["version"]:
            verdicts[number] = {"number": number, "verdict": verdict, "feedback": feedback}

    if judgement.cancel:
        cancelled = [
            {"number": int(k), "verdict": "cancelled", "feedback": ""}
            for k in sorted(out, key=int)
            if out[k]["status"] == WRITTEN
        ]
        return Applied(
            drafts=out,
            plan=dict(plan),
            plan_feedback="",
            verdicts=cancelled,
            decision="cancel",
            written_now=[],
            notice="",
        )

    revive = [sv for sv in judgement.slots if out[str(sv.number)]["status"] == DROPPED]
    for sv in judgement.slots:
        if sv in revive:
            continue
        entry = out[str(sv.number)]
        if sv.verdict == "approve":
            if entry["status"] == WRITTEN:
                entry["status"] = APPROVED
                record(sv.number, "approved", "")
        elif sv.verdict == "drop":
            entry["status"] = DROPPED
            record(sv.number, "dropped", "")
        elif sv.plan_change:
            entry["status"] = REPLAN
            entry["feedback"] = sv.content_change
            plan_lines.append(f"Draft {sv.number}: {sv.plan_change}")
            record(sv.number, "replan", _join(sv.plan_change, sv.content_change))
        else:
            if not sv.content_change:
                print(f"[review] draft {sv.number} judged change, but both halves are empty")
            entry["status"] = REWRITE
            entry["feedback"] = sv.content_change
            record(sv.number, "rewrite", sv.content_change)

    for sv in revive:
        entry = out[str(sv.number)]
        live = sum(1 for e in out.values() if e["status"] != DROPPED)
        if live >= limit:
            notices.append(
                f"To bring draft {sv.number} back: a round holds at most {limit} drafts (final ones count), "
                "so drop one first"
            )
            continue
        if all(slot["number"] != sv.number for slot in slots):
            slots.append({**entry["slot"], "sources": []})
            slots.sort(key=lambda slot: slot["number"])
        written = bool(entry["version"])
        if sv.plan_change:
            entry["status"] = REPLAN
            entry["feedback"] = sv.content_change
            plan_lines.append(f"Draft {sv.number}: {sv.plan_change}")
            record(sv.number, "replan", _join(sv.plan_change, sv.content_change))
        elif not written:
            entry["status"] = PLANNED
            entry["feedback"] = sv.content_change
        elif sv.verdict == "approve":
            entry["status"] = APPROVED
            record(sv.number, "approved", "")
        elif sv.content_change:
            entry["status"] = REWRITE
            entry["feedback"] = sv.content_change
            record(sv.number, "rewrite", sv.content_change)
        else:
            entry["status"] = WRITTEN
            shown_again.append(sv.number)
        print(f"[review] draft {sv.number} is wanted back, revived under its old number as {entry['status']}")

    plan_lines.extend(f"Add one more: {words}" for words in judgement.add)
    if judgement.round_plan_change:
        plan_lines.append(f"Whole round: {judgement.round_plan_change}")
    if judgement.round_content_change:
        for key, entry in out.items():
            if entry["status"] in (APPROVED, DROPPED):
                continue
            entry["feedback"] = _join(entry["feedback"], judgement.round_content_change)
            number = int(key)
            if entry["status"] == WRITTEN:
                entry["status"] = REWRITE
                if number in shown_again:
                    shown_again.remove(number)
                record(number, "rewrite", entry["feedback"])
            elif number in verdicts:
                verdicts[number]["feedback"] = _join(
                    verdicts[number]["feedback"], judgement.round_content_change
                )

    statuses = {entry["status"] for entry in out.values()}
    if plan_lines:
        decision = "replan"
    elif statuses & {REWRITE, PLANNED}:
        decision = "rewrite"
    elif WRITTEN in statuses:
        decision = "wait"
    else:
        decision = "done"
    return Applied(
        drafts=out,
        plan={**plan, "slots": slots},
        plan_feedback="\n".join(plan_lines),
        verdicts=[verdicts[n] for n in sorted(verdicts)],
        decision=decision,
        written_now=sorted(shown_again),
        notice="; ".join(notices),
    )
