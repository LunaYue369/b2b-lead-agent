"""Everything behind plan_drafts: the model call, and the pure function that settles what this round
writes.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import yaml

from delivery.cards import RELATION_TEXT
from models.contact import CardRelation, ContactSource
from triggers.interactive_discovery.drafting.prompts import AI_PLAN_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "drafting.yaml"

EMAIL = "email"
LINKEDIN_MESSAGE = "linkedin_message"
LINKEDIN_NOTE = "linkedin_note"
ARTICLE = "article"
FORMS = (EMAIL, LINKEDIN_MESSAGE, LINKEDIN_NOTE, ARTICLE)
NEEDS_RECIPIENT = (EMAIL, LINKEDIN_MESSAGE, LINKEDIN_NOTE)
_FORM_VALUES = ("", *FORMS)

FORM_TEXT = {
    EMAIL: "email",
    LINKEDIN_MESSAGE: "LinkedIn message",
    LINKEDIN_NOTE: "LinkedIn connection note",
    ARTICLE: "article",
}

SELLING_POINT_TEXT = {
    "moq": "low minimum order (MOQ)",
    "categories": "the categories we specialise in",
    "services": "ODM / OEM / private label",
    "certifications": "certification test coordination (FCC, CE and others)",
    "company": "track record (years, projects delivered, yearly volume)",
    "product_families": "ready platforms to customise",
}

AI_FORM = "form"

COMPANY_NUMBER = 1

PLANNED = "planned"
WRITTEN = "written"
REWRITE = "rewrite"
REPLAN = "replan"
APPROVED = "approved"
DROPPED = "dropped"
STATUSES = (PLANNED, WRITTEN, REWRITE, REPLAN, APPROVED, DROPPED)
TO_WRITE = (PLANNED, REWRITE)

INSIDERS = (CardRelation.MEMBER.value, CardRelation.NOT_LOOKED_UP.value)


@dataclass(frozen=True)
class PlanConfig:
    """config/drafting.yaml, flattened."""

    model: str
    max_tokens: int
    temperature: float
    request_timeout_seconds: float
    max_drafts_per_round: int
    default_language: str
    default_tone: str


def load_plan_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> PlanConfig:
    """Read the plan and defaults sections of config/drafting.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    plan, defaults = raw["plan"], raw["defaults"]
    return PlanConfig(
        model=str(plan["model"]),
        max_tokens=int(plan["max_tokens"]),
        temperature=float(plan["temperature"]),
        request_timeout_seconds=float(plan["request_timeout_seconds"]),
        max_drafts_per_round=int(plan["max_drafts_per_round"]),
        default_language=str(defaults["language"]),
        default_tone=str(defaults["tone"]),
    )


@dataclass(frozen=True)
class AiPlanDraft:
    """One draft as the model read it: what the user said about it, and what the model decided for the
    rest.
    """

    plan_number: int
    user_words: str
    recipient_user_requested: str
    recipient_ai_understood: int
    email_user_requested: str
    email_ai_understood: str
    form_user_requested: str
    emphasis_user_requested: tuple[str, ...]
    form_ai_planned: str
    selling_points_ai_planned: tuple[str, ...]
    opening_ai_planned: int
    reason_ai_planned: str


@dataclass(frozen=True)
class AiPlan:
    """Which drafts this round holds, read from the conversation and completed by the model."""

    count_user_requested: int
    count_user_words: str
    drafts: tuple[AiPlanDraft, ...]
    language_user_requested: str
    tone_user_requested: str
    unsupported: tuple[str, ...]


_DRAFT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "plan_number",
        "user_words",
        "recipient_user_requested",
        "recipient_ai_understood",
        "email_user_requested",
        "email_ai_understood",
        "form_user_requested",
        "emphasis_user_requested",
        "form_ai_planned",
        "selling_points_ai_planned",
        "opening_ai_planned",
        "reason_ai_planned",
    ],
    "properties": {
        "plan_number": {"type": "integer"},
        "user_words": {"type": "string"},
        "recipient_user_requested": {"type": "string"},
        "recipient_ai_understood": {"type": "integer"},
        "email_user_requested": {"type": "string"},
        "email_ai_understood": {"type": "string"},
        "form_user_requested": {"type": "string", "enum": list(_FORM_VALUES)},
        "emphasis_user_requested": {"type": "array", "items": {"type": "string"}},
        "form_ai_planned": {"type": "string", "enum": list(_FORM_VALUES)},
        "selling_points_ai_planned": {"type": "array", "items": {"type": "string"}},
        "opening_ai_planned": {"type": "integer"},
        "reason_ai_planned": {"type": "string"},
    },
}
AI_PLAN_SCHEMA: dict[str, Any] = {
    "name": "draft_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "count_user_requested",
            "count_user_words",
            "drafts",
            "language_user_requested",
            "tone_user_requested",
            "unsupported",
        ],
        "properties": {
            "count_user_requested": {"type": "integer"},
            "count_user_words": {"type": "string"},
            "drafts": {"type": "array", "items": _DRAFT_ITEM_SCHEMA},
            "language_user_requested": {"type": "string"},
            "tone_user_requested": {"type": "string"},
            "unsupported": {"type": "array", "items": {"type": "string"}},
        },
    },
}


class AiPlanCallFailed(RuntimeError):
    """No usable answer came back from the planning call."""


def listed_people(lead: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The people numbered from 2: everyone on the card except the company's own page."""
    return [dict(p) for p in lead["people"] if p["relation"] != CardRelation.OWN_PAGE.value]


def person_line(person: Mapping[str, Any]) -> str:
    """One person as a line: name, position, relation to the company."""
    relation = RELATION_TEXT[CardRelation(person["relation"])]
    about = f"{person['position']}; {relation}" if person["position"] else relation
    return f"{person['name']} ({about})"


def company_line(lead: Mapping[str, Any]) -> str:
    """Line number 1: the company itself."""
    return f"{lead['display_name']}, the company itself (addressed to their team)"


def target_listing(lead: Mapping[str, Any]) -> str:
    """The numbered recipient list, one per line."""
    lines = [f"{COMPANY_NUMBER}. {company_line(lead)}"]
    lines += [f"{i}. {person_line(p)}" for i, p in enumerate(listed_people(lead), start=COMPANY_NUMBER + 1)]
    return "\n".join(lines)


def email_numbers(lead: Mapping[str, Any]) -> list[tuple[str, int, dict[str, Any]]]:
    """The number of every email on the card: owner number, then position under that owner."""
    owner_of = {p["name"]: i for i, p in enumerate(listed_people(lead), start=COMPANY_NUMBER + 1)}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for email in lead["emails"]:
        owner = owner_of.get(email["person_name"], COMPANY_NUMBER)
        grouped.setdefault(owner, []).append(dict(email))
    return [
        (f"{owner}-{k}", owner, email)
        for owner in sorted(grouped)
        for k, email in enumerate(grouped[owner], start=1)
    ]


def email_listing(lead: Mapping[str, Any]) -> str:
    """The numbered email list shown to the model, one per line."""
    lines = [
        f"{number} {email['value']}" + (f" ({email['person_name']}'s)" if email["person_name"] else "")
        for number, _owner, email in email_numbers(lead)
    ]
    return "\n".join(lines) or "(none)"


def selling_point_keys(knowledge: Mapping[str, Any]) -> tuple[str, ...]:
    """The keys of facts.json that can be picked as selling points."""
    return tuple(key for key in knowledge["facts"] if not key.startswith("_"))


def evidence_line(evidence: Mapping[str, Any], *, short: bool = False) -> str:
    """One piece of evidence as a line, for the model and for the plan shown to the user."""
    role = evidence["role"]
    if short and role:
        role = role.split("|")[0].strip()
        if len(role) > _ROLE_LIMIT:
            role = role[:_ROLE_LIMIT].rstrip() + "…"
    who = f"{evidence['author']} ({role})" if role else evidence["author"]
    whose = "first-person" if evidence["first_person"] else "third-party"
    return f"post by {who} on {evidence['when']}, {whose}"


_ROLE_LIMIT = 40


def _knowledge_text(knowledge: Mapping[str, Any]) -> str:
    profile = knowledge["profile"]
    assessment = knowledge["assessment"]
    lines = [
        "Company profile: " + (json.dumps(profile, ensure_ascii=False) if profile else "(not fetched)"),
        f"Why this lead was pushed (score {assessment['score']}): {assessment['analysis']}",
    ]
    if assessment["quotes"]:
        lines.append("Quotes used for scoring: " + "; ".join(assessment["quotes"]))
    lines += ["", "Evidence (to cite one in the opening, use the number in front):"]
    for e in knowledge["evidence"]:
        line = f"[{e['signal_id']}] {evidence_line(e)}: {e['text']}"
        if e["reposted_text"]:
            line += f" (reposting {e['reposted_author']}: {e['reposted_text']})"
        lines.append(line)
    if not knowledge["evidence"]:
        lines.append("(none)")
    keys = ", ".join(selling_point_keys(knowledge))
    lines += [
        "",
        f"What we offer (selling points may only come from these keys: {keys}):",
        json.dumps(knowledge["facts"], ensure_ascii=False),
    ]
    return "\n".join(lines)


def build_messages(
    lines: Sequence[str],
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    *,
    feedback: str,
    previous: Sequence[Mapping[str, Any]],
    drafts: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build the messages for the planning call."""
    about = (
        f"Company: {lead['display_name']}\n"
        f"People and addresses:\n{target_listing(lead)}\n"
        f"Emails on the card:\n{email_listing(lead)}"
    )
    messages = [
        {"role": "system", "content": AI_PLAN_SYSTEM},
        {"role": "user", "content": about},
        {"role": "user", "content": _knowledge_text(knowledge)},
    ]
    if previous:
        messages.append({"role": "user", "content": _revision_text(feedback, previous, drafts, plan)})
    messages.append({"role": "user", "content": "\n".join(lines)})
    return messages


def previous_drafts(ai_plan: Mapping[str, Any], plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each item of the previous plan, labelled with the draft number the user saw."""
    if not ai_plan:
        return []
    number_of = {source: slot["number"] for slot in plan["slots"] for source in slot["sources"]}
    return [
        {"plan_number": number_of.get(i), **{k: v for k, v in draft.items() if k != "plan_number"}}
        for i, draft in enumerate(ai_plan["drafts"])
    ]


def _slot_brief(slot: Mapping[str, Any]) -> str:
    whom = slot["recipient"]["name"] if slot["recipient"] is not None else "the company itself (no. 1)"
    parts = [
        f"{FORM_TEXT[slot['form']]} → {whom}" + (f", sent to {slot['address']}" if slot["address"] else "")
    ]
    if slot["emphasis"]:
        parts.append(f"emphasis {', '.join(slot['emphasis'])}")
    parts.append(f"selling points {', '.join(slot['selling_points'])}")
    parts.append(f"opening cites [{slot['opening']}]" if slot["opening"] else "opening cites no post")
    return "; ".join(parts)


def _revision_text(
    feedback: str,
    previous: Sequence[Mapping[str, Any]],
    drafts: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> str:
    status = {int(k): entry["status"] for k, entry in drafts.items()}
    groups: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    left_out: list[tuple[int, dict[str, Any]]] = []
    for i, item in enumerate(previous):
        draft = {key: value for key, value in item.items() if key != "plan_number"}
        if item["plan_number"] is None:
            left_out.append((i, draft))
        elif status.get(item["plan_number"]) != DROPPED:
            groups.setdefault(item["plan_number"], []).append((i, draft))

    lines = [
        "This round revises the previous plan. Below, following the plan the user saw, is every item of "
        "your previous drafts array.",
        "[i] is the item's position in your previous drafts array (counting from 0), followed by the item "
        "exactly as you filled it in, all eleven fields.",
        'When the user says "draft N" they mean draft N of the plan they saw. Match it through the groups '
        "below, not through array order.",
        "",
    ]
    for number in sorted(groups):
        members = groups[number]
        hint = _STATUS_HINT.get(drafts.get(str(number), {}).get("status", ""), "")
        if len(members) == 1:
            lines.append(f"Draft {number} as the user saw it{hint} is your previous [{members[0][0]}]:")
        else:
            names = " and ".join(f"[{i}]" for i, _draft in members)
            lines.append(
                f"Draft {number} as the user saw it{hint} was merged from your previous {names} "
                "(same recipient, same format and same address, so the program merged them):"
            )
        lines.extend(f"  [{i}] {json.dumps(draft, ensure_ascii=False)}" for i, draft in members)
    for slot in plan["slots"]:
        number = slot["number"]
        if number in groups or status.get(number) == DROPPED:
            continue
        hint = _STATUS_HINT.get(status.get(number, ""), "")
        lines.append(
            f"Draft {number} as the user saw it{hint} has no matching item in your previous drafts. Its "
            "current plan is: "
            f"{_slot_brief(slot)}. Return one item that follows this plan, with plan_number {number}"
        )
    if left_out:
        lines.append(
            "Not in the plan (extra items the program did not take, or items cut by the per-round limit); "
            "the user never saw these:"
        )
        lines.extend(f"  [{i}] {json.dumps(draft, ensure_ascii=False)}" for i, draft in left_out)
    gone = sorted(int(k) for k, entry in drafts.items() if entry["status"] == DROPPED and entry["slot"])
    if gone:
        names = ", ".join(f"draft {n} ({_slot_brief(drafts[str(n)]['slot'])})" for n in gone)
        lines.append(
            f"Already dropped: {names}. Do not return these numbers unless the user asks for one back. "
            "If they do, return one item with that plan_number, filled in as its original plan plus "
            "whatever they want changed"
        )

    lines += [
        "",
        f"What the user said:\n{feedback}",
        "",
        "Revise the previous version and return the complete round of drafts (not only the changed items), "
        "each with a plan_number:",
        "an item continuing draft N above gets N (if that draft was merged from several items, all of them "
        "get N); a new item gets 0.",
        '- A draft the user named ("draft N"): change the items in that group. If it was merged from '
        "several items, change all of them as asked",
        '- Drafts the user did not name, and those marked "return unchanged": copy every item exactly as '
        "shown above, do not improvise",
        "- A draft the user dropped: return none of the items in that group",
        "- Something the user wants added: append it with plan_number 0 and copy their words about it into "
        'user_words (for example "add an article about small batches"); '
        "never leave user_words empty",
        "- Items that were not in the plan: do not return them unless the user mentions them. If you do, "
        "the program treats each as a new draft you added, "
        "and something the user never asked for shows up",
        '- Remarks about the whole round (language, tone, "stress X in all of them"): put them in the outer '
        "fields, or in the matching field of every item",
    ]
    return "\n".join(lines)


_STATUS_HINT = {
    APPROVED: " (final, cannot change, return unchanged)",
    REWRITE: " (the user only wants the text changed; return the plan unchanged)",
    REPLAN: " (the user wants this draft's plan changed)",
}


def untouched_changes(
    previous: Sequence[Mapping[str, Any]],
    ai_plan: Mapping[str, Any],
    feedback: str,
    drafts: Mapping[str, Any],
) -> list[str]:
    """Drafts the user did not mention that the model changed anyway. For logging only."""
    squashed = _squash(feedback)
    kept = {
        (d["user_words"], d["recipient_ai_understood"], d["email_ai_understood"], d["form_user_requested"])
        for d in ai_plan["drafts"]
    }
    notes = []
    for old in previous:
        number = old["plan_number"]
        if number is None or not old["user_words"] or drafts.get(str(number), {}).get("status") == DROPPED:
            continue
        named = {f"draft{number}", f"第{number}份", f"第{_CHINESE_DIGITS.get(number, number)}份"}
        if any(name in squashed for name in named):
            continue
        key = (
            old["user_words"],
            old["recipient_ai_understood"],
            old["email_ai_understood"],
            old["form_user_requested"],
        )
        if key not in kept:
            notes.append(
                f"draft {number} was not named by the user, yet its item is not returned unchanged "
                f"({old['user_words']})"
            )
    return notes


_CHINESE_DIGITS = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}


def _clean(values: Sequence[Any]) -> tuple[str, ...]:
    return tuple(str(s).strip() for s in values if str(s).strip())


def _squash(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _user_text(lines: Sequence[str]) -> str:
    return "".join(_squash(line.removeprefix("User: ")) for line in lines if line.startswith("User: "))


@dataclass(frozen=True)
class _Allowed:
    target_count: int
    email_labels: Collection[str]
    selling_points: Collection[str]
    signal_ids: Collection[int]
    said: str
    revising: bool
    numbers: Collection[int]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_draft(item: Mapping[str, Any], number: int, allowed: _Allowed) -> AiPlanDraft:
    plan_number = item["plan_number"]
    user_words = str(item["user_words"]).strip()
    pick = item["recipient_ai_understood"]
    recipient_words = str(item["recipient_user_requested"]).strip()
    email = str(item["email_user_requested"]).strip()
    email_pick = str(item["email_ai_understood"]).strip()
    form = str(item["form_user_requested"]).strip()
    emphasis = _clean(item["emphasis_user_requested"])
    form_ai = str(item["form_ai_planned"]).strip()
    selling_points = tuple(dict.fromkeys(_clean(item["selling_points_ai_planned"])))
    opening = item["opening_ai_planned"]

    if not _is_int(plan_number) or plan_number < 0:
        raise AiPlanCallFailed(
            f"draft {number}: plan_number is {plan_number!r}, it must be 0 or a number from the plan"
        )
    if plan_number and not allowed.revising:
        print(f"[parse] first plan, yet draft {number} has plan_number={plan_number}; treated as a new draft")
        plan_number = 0
    if plan_number and plan_number not in allowed.numbers:
        raise AiPlanCallFailed(
            f"draft {number}: plan_number is {plan_number}, the previous plan only has "
            f"{sorted(allowed.numbers)}"
        )

    if form not in _FORM_VALUES or form_ai not in _FORM_VALUES:
        raise AiPlanCallFailed(
            f"draft {number}: format is {form!r} / {form_ai!r}, only {_FORM_VALUES} are valid"
        )
    if not _is_int(pick) or not -1 <= pick <= allowed.target_count:
        raise AiPlanCallFailed(
            f"draft {number}: recipient_ai_understood is {pick!r}, the list only goes up to no. "
            f"{allowed.target_count} "
            "(0 not said, -1 no match)"
        )

    if not user_words:
        if recipient_words or pick or email or email_pick or form or emphasis:
            print(
                f"[parse] draft {number} was added by the model, yet the user-said fields are filled in; "
                "ignored"
            )
        recipient_words, pick, email, email_pick, form, emphasis = "", 0, "", "", "", ()

    else:
        if _squash(user_words) not in allowed.said:
            raise AiPlanCallFailed(
                f"draft {number}: user_words {user_words!r} cannot be found in what the user said; the "
                "model may have invented this draft"
            )
        if email and _squash(email) not in allowed.said:
            raise AiPlanCallFailed(
                f"draft {number}: email_user_requested {email!r} was never said by the user"
            )
        if email_pick not in ("", "-1", *allowed.email_labels):
            raise AiPlanCallFailed(
                f"draft {number}: email_ai_understood is {email_pick!r}, "
                f"the card only has email numbers {sorted(allowed.email_labels)}"
            )
        if email_pick and not email:
            raise AiPlanCallFailed(
                f"draft {number} picks email {email_pick!r} without copying the user's words about the "
                "address"
            )
        if pick == -1 and not recipient_words:
            print(
                f"[parse] draft {number}: recipient_ai_understood is -1 with no user words; treated as no "
                "recipient given"
            )
            pick = 0
        if pick == 0 and recipient_words:
            print(
                f'[parse] draft {number} names a recipient "{recipient_words}" with number 0; treated as '
                "not on the list (-1)"
            )
            pick = -1
        heard_emphasis = tuple(e for e in emphasis if _squash(e) in allowed.said)
        if heard_emphasis != emphasis:
            dropped = [e for e in emphasis if e not in heard_emphasis]
            print(
                f"[parse] draft {number}: emphasis {dropped} cannot be found in what the user said; not "
                "counted as theirs"
            )
            emphasis = heard_emphasis

    if allowed.revising and user_words and form and form_ai and form_ai != form:
        print(
            f"[parse] draft {number}: on a revision the format was put in the model half ({form} / "
            f"{form_ai}); treated as changed to {form_ai}"
        )
        form, form_ai = form_ai, ""

    if not form and not email and not form_ai:
        raise AiPlanCallFailed(f"draft {number}: the user gave no format and form_ai_planned is empty")
    if not selling_points:
        raise AiPlanCallFailed(f"draft {number} has no selling point")
    unknown = [key for key in selling_points if key not in allowed.selling_points]
    if unknown:
        raise AiPlanCallFailed(
            f"draft {number}: selling points {unknown} are not keys of facts.json, only "
            f"{list(allowed.selling_points)} are valid"
        )
    if not _is_int(opening) or (opening != 0 and opening not in allowed.signal_ids):
        raise AiPlanCallFailed(
            f"draft {number}: opening_ai_planned is {opening!r}, "
            f"this company's evidence only has {sorted(allowed.signal_ids)} (0 = cite nothing)"
        )

    return AiPlanDraft(
        plan_number=plan_number,
        user_words=user_words,
        recipient_user_requested=recipient_words,
        recipient_ai_understood=pick,
        email_user_requested=email,
        email_ai_understood=email_pick,
        form_user_requested=form,
        emphasis_user_requested=emphasis,
        form_ai_planned=form_ai,
        selling_points_ai_planned=selling_points,
        opening_ai_planned=opening,
        reason_ai_planned=str(item["reason_ai_planned"]).strip(),
    )


def parse_ai_plan(
    payload: Mapping[str, Any],
    lines: Sequence[str],
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    *,
    revising: bool,
    numbers: Collection[int] = (),
) -> AiPlan:
    """Turn the model's JSON into an AiPlan and validate every draft."""
    allowed = _Allowed(
        target_count=1 + len(listed_people(lead)),
        email_labels={number for number, _owner, _email in email_numbers(lead)},
        selling_points=selling_point_keys(knowledge),
        signal_ids={e["signal_id"] for e in knowledge["evidence"]},
        said=_user_text(lines),
        revising=revising,
        numbers=frozenset(numbers),
    )
    try:
        count = payload["count_user_requested"]
        count_words = str(payload["count_user_words"]).strip()
        raw_drafts = payload["drafts"]
        language = str(payload["language_user_requested"]).strip()
        tone = str(payload["tone_user_requested"]).strip()
        unsupported = _clean(payload["unsupported"])
        drafts = [_parse_draft(item, number, allowed) for number, item in enumerate(raw_drafts, start=1)]
    except KeyError as err:
        raise AiPlanCallFailed(
            f"the reply is missing the key {err.args[0]!r}. With a strict schema this should not happen; "
            "AI_PLAN_SCHEMA and "
            "parse_ai_plan have probably drifted apart. Reply: "
            f"{json.dumps(payload, ensure_ascii=False, default=str)[:300]}"
        ) from err
    if not _is_int(count) or count < 0:
        raise AiPlanCallFailed(f"count_user_requested is {count!r}, it must be 0 or a positive integer")
    if count and (not count_words or _squash(count_words) not in allowed.said):
        print(
            f"[parse] the words for count {count}, {count_words!r}, cannot be found in what the user said; "
            "treated as no count given"
        )
        count, count_words = 0, ""
    if language and _squash(language) not in allowed.said:
        print(f"[parse] language {language!r} cannot be found in what the user said; treated as not given")
        language = ""
    if tone and _squash(tone) not in allowed.said:
        print(f"[parse] tone {tone!r} cannot be found in what the user said; treated as not given")
        tone = ""

    heard = [d for d in drafts if d.user_words]
    added = [d for d in drafts if not d.user_words]
    if not heard and not count and not added:
        raise AiPlanCallFailed("the user specified no draft and the model added none")

    return AiPlan(
        count_user_requested=count,
        count_user_words=count_words if count else "",
        drafts=tuple(heard + added),
        language_user_requested=language,
        tone_user_requested=tone,
        unsupported=unsupported,
    )


def read_ai_plan(
    client: Any,
    lines: Sequence[str],
    lead: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    *,
    feedback: str,
    previous: Sequence[Mapping[str, Any]],
    drafts: Mapping[str, Any],
    plan: Mapping[str, Any],
    config: PlanConfig,
) -> AiPlan:
    """Ask the model to read the conversation into an AiPlan. Costs a little."""
    messages = build_messages(
        lines, lead, knowledge, feedback=feedback, previous=previous, drafts=drafts, plan=plan
    )
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": AI_PLAN_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise AiPlanCallFailed(f"request failed: {type(err).__name__}: {err}") from err

    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise AiPlanCallFailed(
            f"output cut off at max_tokens={config.max_tokens}; raise plan.max_tokens in config/drafting.yaml"
        )
    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise AiPlanCallFailed(f"the model refused: {refusal}")
    content = choice.message.content
    if content is None:
        raise AiPlanCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as err:
        raise AiPlanCallFailed(
            f"the reply is not valid JSON: {err}. First 200 characters: {content[:200]}"
        ) from err
    if not isinstance(payload, dict):
        raise AiPlanCallFailed(
            f"the JSON reply is not an object but {type(payload).__name__}: {content[:200]}"
        )
    numbers = {slot["number"] for slot in plan.get("slots", [])} | {
        int(k) for k, entry in drafts.items() if entry["status"] == DROPPED and entry["slot"]
    }
    return parse_ai_plan(payload, lines, lead, knowledge, revising=bool(previous), numbers=numbers)


def ai_plan_to_state(ai_plan: AiPlan) -> dict[str, Any]:
    """Flatten an AiPlan into a plain dictionary for state."""
    return {
        "count_user_requested": ai_plan.count_user_requested,
        "count_user_words": ai_plan.count_user_words,
        "drafts": [
            {
                "plan_number": d.plan_number,
                "user_words": d.user_words,
                "recipient_user_requested": d.recipient_user_requested,
                "recipient_ai_understood": d.recipient_ai_understood,
                "email_user_requested": d.email_user_requested,
                "email_ai_understood": d.email_ai_understood,
                "form_user_requested": d.form_user_requested,
                "emphasis_user_requested": list(d.emphasis_user_requested),
                "form_ai_planned": d.form_ai_planned,
                "selling_points_ai_planned": list(d.selling_points_ai_planned),
                "opening_ai_planned": d.opening_ai_planned,
                "reason_ai_planned": d.reason_ai_planned,
            }
            for d in ai_plan.drafts
        ],
        "language_user_requested": ai_plan.language_user_requested,
        "tone_user_requested": ai_plan.tone_user_requested,
        "unsupported": list(ai_plan.unsupported),
    }


@dataclass(frozen=True)
class PlanSlot:
    """How one draft is written: to whom, which format, which address, which selling points, which opening."""

    number: int
    plan_version: int
    user_words: str
    recipient: dict[str, Any] | None
    recipient_user_requested: str
    email_user_requested: str
    form: str
    address: str | None
    emphasis: tuple[str, ...]
    selling_points: tuple[str, ...]
    opening: int
    reason: str
    ai_decides: tuple[str, ...]
    notes: tuple[str, ...]
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    """How this round is written: every PlanSlot plus the shared language and tone."""

    slots: tuple[PlanSlot, ...]
    language: str
    tone: str
    unsupported: tuple[str, ...]
    notes: tuple[str, ...]
    ai_plans_all: bool


def _pick_address(
    recipient: Mapping[str, Any] | None, emails: Sequence[Mapping[str, Any]]
) -> tuple[str, str]:
    if recipient is not None:
        own = [e for e in emails if e["person_name"] == recipient["name"]]
        if own:
            return own[0]["value"], ""
    site = [e for e in emails if e["source"] == ContactSource.WEBSITE.value]
    address = (site or list(emails))[0]["value"]
    if recipient is None:
        if site:
            return address, ""
        return (
            address,
            f"This company has no public address on its website; sending to {address} from the card",
        )
    where = "the public address on the website" if site else "another address on the card"
    return address, f"No email found for {recipient['name']}; sending to {where}, {address}"


def _looks_like_address(said: str) -> bool:
    return "@" in said


def _finalize_slot(number: int, draft: Mapping[str, Any], lead: Mapping[str, Any], source: int) -> PlanSlot:
    people, emails = listed_people(lead), lead["emails"]
    name = lead["display_name"]
    notes: list[str] = []

    said_email = draft["email_user_requested"]
    numbered = email_numbers(lead)
    chosen = next(
        ((owner, email) for number, owner, email in numbered if number == draft["email_ai_understood"]), None
    )
    if chosen is None and _looks_like_address(said_email):
        chosen = next(
            (
                (owner, email)
                for _n, owner, email in numbered
                if email["value"].casefold() == said_email.casefold()
            ),
            None,
        )

    if draft["form_user_requested"]:
        form, ai_decides = draft["form_user_requested"], ()
    elif said_email:
        form, ai_decides = EMAIL, ()
    else:
        form, ai_decides = draft["form_ai_planned"], (AI_FORM,)

    pick = draft["recipient_ai_understood"]
    recipient = None
    if form == ARTICLE:
        if pick > COMPANY_NUMBER:
            notes.append(f"An article is not addressed to a person; it is written about {name} as a company")
    elif pick > COMPANY_NUMBER or (pick <= 0 and form == EMAIL and chosen is not None):
        owner = pick if pick > COMPANY_NUMBER else chosen[0]
        if owner > COMPANY_NUMBER:
            recipient = people[owner - COMPANY_NUMBER - 1]
            if recipient["relation"] not in INSIDERS:
                notes.append(f"{person_line(recipient)}; writing to them anyway")
        if pick == -1:
            whom = recipient["name"] if recipient is not None else f"{name} as a company"
            notes.append(
                f'"{draft["recipient_user_requested"]}" is not on the list; writing to the owner of this '
                f"address, {whom}"
            )
    elif pick == -1:
        notes.append(
            f'"{draft["recipient_user_requested"]}" is not on the list, so this one goes to '
            f"{company_line(lead)} for now; "
            "tell me which number on the list you meant and I will change it"
        )
    elif pick == 0 and form in NEEDS_RECIPIENT and draft["user_words"]:
        notes.append(f"No recipient given; writing to {company_line(lead)}")
    if recipient is None and form in (LINKEDIN_MESSAGE, LINKEDIN_NOTE):
        notes.append(
            "A LinkedIn message goes to one person or a company page; this one is addressed to the company "
            "and you decide who receives it"
        )

    address = None
    if form == EMAIL:
        if chosen is not None:
            address = chosen[1]["value"]
            target = COMPANY_NUMBER if recipient is None else people.index(recipient) + COMPANY_NUMBER + 1
            if chosen[0] != target:
                owner = chosen[1]["person_name"]
                owner_text = f"{owner}'s address" if owner else f"the address on {name}'s website"
                whom = recipient["name"] if recipient is not None else f"{name} as a company"
                notes.append(
                    f"{address} is {owner_text} while the greeting is for {whom}; sending as you asked"
                )
        elif said_email and _looks_like_address(said_email):
            address = said_email
            notes.append(f"{said_email} is not an address on the card; sending there as you asked")
        elif emails:
            address, note = _pick_address(recipient, emails)
            if said_email:
                notes.append(
                    f'Could not tell which address "{said_email}" is; defaulting to {address}. Give the '
                    "email number to change it"
                )
            elif note:
                notes.append(note)
        else:
            notes.append(
                "No email was found for this company; the email is written anyway and you will need to find "
                "an address before sending"
            )

    return PlanSlot(
        number=number,
        plan_version=1,
        user_words=draft["user_words"],
        recipient=recipient,
        recipient_user_requested=draft["recipient_user_requested"],
        email_user_requested=said_email,
        form=form,
        address=address,
        emphasis=tuple(draft["emphasis_user_requested"]),
        selling_points=tuple(draft["selling_points_ai_planned"]),
        opening=draft["opening_ai_planned"],
        reason=draft["reason_ai_planned"],
        ai_decides=ai_decides,
        notes=tuple(notes),
        sources=(source,),
    )


def _same_draft_key(slot: PlanSlot) -> tuple[str, str, str] | None:
    if slot.ai_decides or slot.form == ARTICLE:
        return None
    whom = slot.recipient["name"] if slot.recipient is not None else ""
    return whom, slot.form, slot.address or ""


def _combine(earlier: PlanSlot, slot: PlanSlot) -> PlanSlot:
    return replace(
        earlier,
        user_words="; ".join(w for w in (earlier.user_words, slot.user_words) if w),
        emphasis=tuple(dict.fromkeys(earlier.emphasis + slot.emphasis)),
        selling_points=tuple(dict.fromkeys(earlier.selling_points + slot.selling_points)),
        opening=earlier.opening or slot.opening,
        reason="; ".join(r for r in (earlier.reason, slot.reason) if r),
        notes=tuple(dict.fromkeys(earlier.notes + slot.notes)),
        sources=earlier.sources + slot.sources,
    )


def _merge_repeats(
    slots: Sequence[PlanSlot], frozen: Collection[int]
) -> tuple[list[PlanSlot], list[str], list[int]]:
    kept: list[PlanSlot] = []
    notes: list[str] = []
    gone: list[int] = []
    for slot in slots:
        key = None if slot.number in frozen else _same_draft_key(slot)
        earlier = next(
            (k for k in kept if key is not None and k.number not in frozen and _same_draft_key(k) == key),
            None,
        )
        if earlier is None:
            kept.append(slot)
            continue
        whom = slot.recipient["name"] if slot.recipient else "the company"
        notes.append(
            f"Draft {slot.number} and draft {earlier.number} are the same {FORM_TEXT[slot.form]} to {whom}; "
            "merged into one"
        )
        kept[kept.index(earlier)] = _combine(earlier, slot)
        gone.append(slot.number)
    return kept, notes, gone


def _plan_key(slot: PlanSlot, language: str, tone: str) -> tuple:
    whom = slot.recipient["name"] if slot.recipient is not None else ""
    return (
        whom,
        slot.form,
        slot.address or "",
        slot.emphasis,
        slot.selling_points,
        slot.opening,
        language,
        tone,
    )


@dataclass(frozen=True)
class Finalized:
    """The result of finalize_plan: this version of the plan and the drafts dropped in it."""

    plan: Plan
    dropped: tuple[int, ...]


def finalize_plan(
    ai_plan: Mapping[str, Any],
    lead: Mapping[str, Any],
    config: PlanConfig,
    *,
    previous: Mapping[str, Any],
    drafts: Mapping[str, Any],
) -> Finalized:
    """Combine what the model proposed with what the card holds into the plan of this round. Pure."""
    revising = bool(previous)
    status = {int(k): entry["status"] for k, entry in drafts.items()}
    indexed = list(enumerate(ai_plan["drafts"]))
    old = {
        slot["number"]: slot
        for slot in (previous["slots"] if revising else [])
        if status.get(slot["number"]) != DROPPED
    }
    revived = {
        d["plan_number"]: drafts[str(d["plan_number"])]["slot"]
        for _i, d in indexed
        if status.get(d["plan_number"]) == DROPPED
    }
    known = {**old, **revived}
    approved = {n for n in old if status[n] == APPROVED}
    next_number = max([0, *known, *status]) + 1
    limit = config.max_drafts_per_round
    count = ai_plan["count_user_requested"]
    notes: list[str] = []
    dropped: list[int] = []

    kept: list[PlanSlot] = []
    for number, old_slot in sorted(known.items()):
        group = [(i, d) for i, d in indexed if d["plan_number"] == number]
        if number in approved:
            if not group:
                print(f"[plan] draft {number} is final; the model did not return it, kept as is")
            kept.append(replace(_slot_from_state(old_slot), sources=tuple(i for i, _d in group)))
            continue
        if not group:
            dropped.append(number)
            continue
        parts = [_finalize_slot(number, d, lead, i) for i, d in group]
        merged = parts[0]
        for part in parts[1:]:
            merged = _combine(merged, part)
        kept.append(merged)

    fresh = [(i, d) for i, d in indexed if not d["plan_number"]]
    heard = [(i, d) for i, d in fresh if d["user_words"]]
    added = [(i, d) for i, d in fresh if not d["user_words"]]
    ai_plans_all = not count and not any(d["user_words"] for _i, d in indexed)
    new = [_finalize_slot(next_number + k, d, lead, i) for k, (i, d) in enumerate(heard)]

    slots, merged_notes, gone = _merge_repeats(kept + new, approved)
    notes.extend(merged_notes)
    dropped.extend(n for n in gone if n in known)

    if len(slots) > limit:
        over = len(slots) - limit
        slots = slots[:limit]
        if revising:
            notes.append(
                f"At most {limit} drafts per round (final ones count); {over} new one(s) were not added. "
                "Drop a draft first to add more"
            )
        else:
            notes.append(
                f"At most {limit} drafts per round; writing the first {limit} now, the rest next round"
            )
    if count > limit and not revising:
        if not any(note.startswith("At most") for note in notes):
            notes.append(
                f"You asked for {count} drafts; at most {limit} per round, so this round has {limit}"
            )
        count = limit

    said = len(slots)
    if revising:
        extra = added[: max(0, limit - said)]
    elif ai_plans_all:
        extra = added[:limit]
    elif count > said:
        extra = added[: count - said]
        total = said + len(extra)
        if total == count:
            notes.append(
                f"You asked for {count} drafts and described {said}; I decide the other {len(extra)}"
            )
        else:
            notes.append(
                f"You asked for {count} drafts and described {said}; I added {len(extra)}, {total} in total"
            )
    else:
        if count and count < said:
            notes.append(f"You asked for {count} drafts but I heard {said}; writing {said}")
        if added:
            print(
                f"[plan] the user said what to write; dropping the {len(added)} extra drafts the model added"
            )
        extra = []
    slots += [_finalize_slot(next_number + len(heard) + k, d, lead, i) for k, (i, d) in enumerate(extra)]

    renumbered: list[PlanSlot] = []
    number = next_number
    for slot in slots:
        if slot.number in known:
            renumbered.append(slot)
        else:
            renumbered.append(replace(slot, number=number))
            number += 1

    language = ai_plan["language_user_requested"] or config.default_language
    if not ai_plan["language_user_requested"]:
        notes.append(f"No language given; using the default, {config.default_language}")
    tone = ai_plan["tone_user_requested"] or config.default_tone
    if not ai_plan["tone_user_requested"]:
        notes.append(f"No tone given; using the default: {config.default_tone}")

    versioned: list[PlanSlot] = []
    for slot in renumbered:
        if slot.number not in known:
            versioned.append(slot)
            continue
        before = _slot_from_state(known[slot.number])
        if slot.number in approved:
            versioned.append(slot)
            continue
        same = _plan_key(before, previous["language"], previous["tone"]) == _plan_key(slot, language, tone)
        versioned.append(replace(slot, plan_version=before.plan_version + (0 if same else 1)))

    plan = Plan(
        slots=tuple(versioned),
        language=language,
        tone=tone,
        unsupported=tuple(ai_plan["unsupported"]),
        notes=tuple(notes),
        ai_plans_all=ai_plans_all,
    )
    return Finalized(plan=plan, dropped=tuple(sorted(set(dropped))))


def new_entry() -> dict[str, Any]:
    """A new ledger entry: planned, not written yet."""
    return {
        "status": PLANNED,
        "version": 0,
        "plan_version": 0,
        "text": "",
        "feedback": "",
        "problems": [],
        "slot": None,
    }


def copy_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a ledger entry, lists included. State must never be changed in place."""
    return {**entry, "problems": list(entry["problems"])}


def drafts_after_plan(drafts: Mapping[str, Any], finalized: Finalized) -> dict[str, Any]:
    """The ledger after a plan version is settled. Pure; returns a new dictionary."""
    out = {key: copy_entry(entry) for key, entry in drafts.items()}
    for number in finalized.dropped:
        out[str(number)]["status"] = DROPPED
    for slot in finalized.plan.slots:
        key = str(slot.number)
        entry = out.get(key)
        if entry is None:
            out[key] = new_entry() | {"slot": slot_to_state(slot)}
            continue
        entry["slot"] = slot_to_state(slot)
        if entry["status"] == APPROVED:
            continue
        if entry["status"] == DROPPED:
            print(
                f"[plan] draft {key} was dropped and is wanted back; revived under its number and written "
                "from scratch"
            )
            entry["status"] = PLANNED
            continue
        if entry["version"] == 0 or slot.plan_version != entry["plan_version"]:
            if entry["status"] == WRITTEN:
                print(
                    f"[plan] draft {key} was not named but its plan changed; text discarded, rewriting to "
                    "the new plan"
                )
            entry["status"] = PLANNED
        elif entry["status"] == REPLAN:
            print(f"[plan] draft {key} was to be replanned, but its plan did not change")
            entry["status"] = REWRITE if entry["feedback"] else PLANNED
    return out


def plan_to_state(plan: Plan) -> dict[str, Any]:
    """Flatten a Plan into a plain dictionary for state."""
    return {
        "slots": [slot_to_state(slot) for slot in plan.slots],
        "language": plan.language,
        "tone": plan.tone,
        "unsupported": list(plan.unsupported),
        "notes": list(plan.notes),
        "ai_plans_all": plan.ai_plans_all,
    }


def slot_to_state(slot: PlanSlot) -> dict[str, Any]:
    """Flatten one PlanSlot into a dictionary."""
    return {
        "number": slot.number,
        "plan_version": slot.plan_version,
        "user_words": slot.user_words,
        "recipient": dict(slot.recipient) if slot.recipient is not None else None,
        "recipient_user_requested": slot.recipient_user_requested,
        "email_user_requested": slot.email_user_requested,
        "form": slot.form,
        "address": slot.address,
        "emphasis": list(slot.emphasis),
        "selling_points": list(slot.selling_points),
        "opening": slot.opening,
        "reason": slot.reason,
        "ai_decides": list(slot.ai_decides),
        "notes": list(slot.notes),
        "sources": list(slot.sources),
    }


def _slot_from_state(slot: Mapping[str, Any]) -> PlanSlot:
    return PlanSlot(
        number=slot["number"],
        plan_version=slot["plan_version"],
        user_words=slot["user_words"],
        recipient=dict(slot["recipient"]) if slot["recipient"] is not None else None,
        recipient_user_requested=slot["recipient_user_requested"],
        email_user_requested=slot["email_user_requested"],
        form=slot["form"],
        address=slot["address"],
        emphasis=tuple(slot["emphasis"]),
        selling_points=tuple(slot["selling_points"]),
        opening=slot["opening"],
        reason=slot["reason"],
        ai_decides=tuple(slot["ai_decides"]),
        notes=tuple(slot["notes"]),
        sources=tuple(slot["sources"]),
    )


def plan_from_state(plan: Mapping[str, Any]) -> Plan:
    """The reverse of plan_to_state."""
    return Plan(
        slots=tuple(_slot_from_state(slot) for slot in plan["slots"]),
        language=plan["language"],
        tone=plan["tone"],
        unsupported=tuple(plan["unsupported"]),
        notes=tuple(plan["notes"]),
        ai_plans_all=plan["ai_plans_all"],
    )


def recipient_text(slot: PlanSlot, lead: Mapping[str, Any]) -> str:
    """Who a draft is for, in words for a person."""
    return person_line(slot.recipient) if slot.recipient is not None else company_line(lead)


def form_text(slot: PlanSlot) -> str:
    """Which format a draft has, in words for a person; an email includes its address."""
    text = FORM_TEXT[slot.form]
    return f"{text}, sent to {slot.address}" if slot.address else text


def selling_point_text(key: str) -> str:
    """A selling point in words for a person; unknown keys are printed as they are."""
    return SELLING_POINT_TEXT.get(key, key)
