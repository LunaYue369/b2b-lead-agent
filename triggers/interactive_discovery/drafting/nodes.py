"""The nodes of the drafting graph. Nodes only orchestrate: read state, call the layers below, return a
dict.
"""

from __future__ import annotations

import dataclasses
import pathlib

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from delivery.cards import EMAIL_STATUS_TEXT
from discovery.analyzer import load_facts
from models import DraftEvidence
from models.contact import CardPerson, CardRelation, CompanyProfile, ContactSource
from persistence import contacts_db, db, draft_db, lead_db
from query_intelligence.knowledge import load_avoid
from triggers.contacts import card_contacts
from triggers.harvest import build_llm_client
from triggers.interactive_discovery.drafting.feedback import (
    apply_feedback,
    load_feedback_config,
    read_feedback,
)
from triggers.interactive_discovery.drafting.messages import drafts_summary, drafts_text, plan_text
from triggers.interactive_discovery.drafting.planner import (
    COMPANY_NUMBER,
    TO_WRITE,
    WRITTEN,
    ai_plan_to_state,
    company_line,
    copy_entry,
    drafts_after_plan,
    email_numbers,
    finalize_plan,
    listed_people,
    load_plan_config,
    person_line,
    plan_from_state,
    plan_to_state,
    previous_drafts,
    read_ai_plan,
    untouched_changes,
)
from triggers.interactive_discovery.drafting.reply import load_reply_config, read_decision
from triggers.interactive_discovery.drafting.revisions import revision_row
from triggers.interactive_discovery.drafting.state import DraftingState
from triggers.interactive_discovery.drafting.writer import load_write_config, write_one

DRAFTING_KNOWLEDGE_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "drafting_knowledge.yaml"


def retrieve_knowledge(state: DraftingState) -> dict:
    """Fetch everything drafting needs from the database and config. Read-only, free, no model."""
    lead_id = state["lead_id"]

    with db.connect() as conn, conn.cursor() as cur:
        inputs = contacts_db.contact_inputs(cur, [lead_id])
        contacts = card_contacts(cur, [lead_id])[lead_id]
        profile = contacts_db.latest_profiles(cur, [lead_id]).get(lead_id)
        source = lead_db.draft_source(cur, lead_id)

    if lead_id not in inputs or source is None:
        raise ValueError(f"no lead with id={lead_id} in leads")
    lead, _authors = inputs[lead_id]

    emails = [
        {
            "value": e.value,
            "source": e.source.value,
            "person_name": e.person_name,
            "email_status": e.email_status,
            "catch_all": e.catch_all,
            "quality_score": e.quality_score,
        }
        for e in contacts.emails
        if e.other_company is None
    ]

    people = [
        {
            "name": p.name,
            "relation": p.relation.value,
            "position": p.position,
            "profile_url": p.profile_url,
        }
        for p in contacts.people
    ]

    knowledge = {
        "profile": _profile_dict(profile),
        "assessment": {
            "score": source.score,
            "analysis": source.analysis,
            "quotes_mean": source.quotes_mean,
            "quotes": list(source.quotes),
        },
        "evidence": [_evidence_dict(e, contacts.people) for e in source.evidence],
        "facts": load_facts(),
        "avoid": [dataclasses.asdict(note) for note in load_avoid(DRAFTING_KNOWLEDGE_PATH)],
    }

    round_start = len(state["messages"]) - (1 if state["request"] else 0)

    return {
        "lead": {"display_name": lead.display_name, "emails": emails, "people": people},
        "knowledge": knowledge,
        "round_start": round_start,
    }


def _profile_dict(profile: CompanyProfile | None) -> dict:
    if profile is None:
        return {}
    raw = profile.raw
    return {
        "website": profile.website,
        "employee_count_range": profile.employee_count_range,
        "founded_year": profile.founded_year,
        "location": profile.location,
        "industries": list(profile.industries),
        "tagline": raw.get("tagline") or None,
        "description": raw.get("description") or None,
        "specialities": [str(s) for s in raw.get("specialities") or []],
    }


_OWN_VOICE = (CardRelation.MEMBER, CardRelation.OWN_PAGE, CardRelation.NOT_LOOKED_UP)


def _is_own_voice(evidence: DraftEvidence, people: tuple[CardPerson, ...]) -> bool:
    if evidence.lead_type.is_first_person:
        return True
    author = evidence.author.casefold()
    return any(
        p.relation in _OWN_VOICE and p.name.casefold() == author and p.post_url == evidence.url
        for p in people
    )


def _evidence_dict(evidence: DraftEvidence, people: tuple[CardPerson, ...]) -> dict:
    return {
        "signal_id": evidence.signal_id,
        "lead_type": evidence.lead_type.value,
        "first_person": _is_own_voice(evidence, people),
        "author": evidence.author,
        "role": evidence.role,
        "when": evidence.when,
        "url": evidence.url,
        "text": evidence.text,
        "reposted_author": evidence.reposted_author,
        "reposted_text": evidence.reposted_text,
    }


def _email_brief(email: dict, *, with_owner: bool = True) -> str:
    if email["source"] == ContactSource.WEBSITE.value:
        return f"{email['value']}: published on the company website, not verified separately"

    whose = f" ({email['person_name']}'s)" if with_owner and email["person_name"] else ""
    parts = []
    if email["email_status"]:
        status = email["email_status"]
        parts.append(EMAIL_STATUS_TEXT.get(status, f'provider says "{status}"'))
    if email["catch_all"]:
        parts.append("the domain accepts mail for any address, so nothing confirms this mailbox is in use")
    if email["quality_score"] is not None:
        parts.append(f"quality score {email['quality_score']} / 100")
    trust = "; ".join(parts) if parts else "found on a LinkedIn profile, the provider gave no confidence"
    return f"{email['value']}{whose}: {trust}"


_FORMS_TEXT = (
    "Four formats are available: email, LinkedIn message, LinkedIn connection note "
    "(a note is at most 300 characters; a message may not arrive if you are not connected yet, a note "
    "always does), "
    "and an article (not addressed to a person; it applies our selling points to this company)."
)


def request_question(lead: dict, *, max_drafts: int) -> str:
    """The bot's opening question when drafting starts from a button click."""
    name = lead["display_name"]
    people, emails = listed_people(lead), lead["emails"]
    lines = [
        f"What outreach should I write for {name}? You can ask for several at once (up to {max_drafts}). "
        "Say as much or as little as you like for each; I decide whatever you leave out.",
        "",
        "People and addresses:",
    ]

    by_owner: dict[int, list[tuple[str, dict]]] = {}
    for number, owner, email in email_numbers(lead):
        by_owner.setdefault(owner, []).append((number, email))

    targets = [(COMPANY_NUMBER, company_line(lead))]
    targets += [(i, person_line(p)) for i, p in enumerate(people, start=COMPANY_NUMBER + 1)]
    for i, line in targets:
        lines.append(f"{i}. {line}")
        for number, email in by_owner.get(i, []):
            lines.append(f"   email {number} {_email_brief(email, with_owner=i == COMPANY_NUMBER)}")
    lines.append("")

    lines.append(_FORMS_TEXT)
    if not emails:
        lines.append(
            "No email was found for this company. An email can still be written; you will need to find the "
            "address before sending."
        )
    who = f"no. {COMPANY_NUMBER + 1}" if people else f"no. {COMPANY_NUMBER}"
    lines.append("")
    lines.append(
        f'You can answer like this: "email {who} and stress the low MOQ, plus an article on small-batch '
        'production". '
        + (
            f'To pick an address, give its number, for example "send it to {email_numbers(lead)[0][0]}". '
            if emails
            else ""
        )
        + (
            f"Anything without a recipient goes to no. {COMPANY_NUMBER}, the company itself. You can also "
            'reply "you decide".'
        )
    )
    return "\n".join(lines)


def ask_request(state: DraftingState) -> dict:
    """Ask what to write for this company and wait. First interrupt of the graph."""
    reply = interrupt({"kind": "drafting_request", "question": _first_question(state)})

    return {
        "messages": [f"AI: {_first_question(state)}", f"User: {reply}"],
        "request": str(reply),
    }


def plan_drafts(state: DraftingState) -> dict:
    """Plan this round: one model call reads the user and fills the gaps, then code grounds it on the card."""
    config = load_plan_config()
    client = build_llm_client()

    previous = previous_drafts(state["ai_plan"], state["plan"])
    feedback = state["plan_feedback"] if previous else ""
    result = read_ai_plan(
        client,
        state["messages"][state["round_start"] :],
        state["lead"],
        state["knowledge"],
        feedback=feedback,
        previous=previous,
        drafts=state["drafts"],
        plan=state["plan"],
        config=config,
    )
    parts = ", ".join(
        f"{d.form_user_requested or d.form_ai_planned or '?'}->{d.recipient_ai_understood} "
        f"[{','.join(d.selling_points_ai_planned)}]"
        for d in result.drafts
    )
    print(f"[node] plan_drafts planned {len(result.drafts)} drafts: {parts}")

    ai_plan = ai_plan_to_state(result)
    for note in untouched_changes(previous, ai_plan, feedback, state["drafts"]):
        print(f"[node] plan_drafts {note}")
    finalized = finalize_plan(ai_plan, state["lead"], config, previous=state["plan"], drafts=state["drafts"])
    drafts = drafts_after_plan(state["drafts"], finalized)

    return {"ai_plan": ai_plan, "plan": plan_to_state(finalized.plan), "drafts": drafts}


def await_plan(state: DraftingState) -> dict:
    """Send the plan and wait for the reply. Second interrupt of the graph."""
    reply = interrupt({"kind": "drafting_plan", "question": plan_text(state)})

    return {
        "messages": [f"AI: {plan_text(state)}", f"User: {reply}"],
        "plan_feedback": str(reply),
    }


def classify_plan_reply(state: DraftingState) -> dict:
    """Classify the reply to the plan as revise, approve or cancel."""
    judgement = read_decision(
        build_llm_client(),
        state["messages"][state["round_start"] :],
        feedback=state["plan_feedback"],
        config=load_reply_config(),
    )
    decision = judgement.decision

    if decision == "approve" and not state["plan"]["slots"]:
        print(
            f"[node] classify_plan_reply said approve, but the plan has no drafts; changed to revise. "
            f"Reason: {judgement.reason}"
        )
        return {"decision": "revise"}

    print(f"[node] classify_plan_reply said {decision}. Reason: {judgement.reason}")
    if decision == "revise":
        return {"decision": decision}
    if decision == "cancel":
        cancelled = [
            {"number": int(k), "verdict": "cancelled", "feedback": ""}
            for k in sorted(state["drafts"], key=int)
            if state["drafts"][k]["status"] == WRITTEN
        ]
        return {"decision": decision, "plan_feedback": "", "verdicts": cancelled}
    return {"decision": decision, "plan_feedback": ""}


def _first_question(state: DraftingState) -> str:
    return request_question(state["lead"], max_drafts=load_plan_config().max_drafts_per_round)


def write_draft(state: DraftingState) -> dict:
    """Write every draft that is planned or due for a rewrite, one model call each, then check it in code."""
    config = load_write_config()
    client = build_llm_client()
    plan = plan_from_state(state["plan"])
    drafts = {key: copy_entry(entry) for key, entry in state["drafts"].items()}
    written: list[int] = []
    for slot in plan.slots:
        key = str(slot.number)
        if drafts[key]["status"] not in TO_WRITE:
            continue
        drafts[key] = write_one(client, slot, plan, state["lead"], state["knowledge"], drafts[key], config)
        written.append(slot.number)
    print(f"[node] write_draft wrote {written}")
    return {"drafts": drafts, "written_now": sorted(set(state["written_now"]) | set(written))}


def await_write(state: DraftingState) -> dict:
    """Send the drafts just written and wait. Third interrupt of the graph."""
    reply = interrupt({"kind": "drafting_write", "question": drafts_text(state)})

    return {
        "messages": [f"AI: {drafts_summary(state)}", f"User: {reply}"],
        "draft_feedback": str(reply),
    }


def classify_feedback(state: DraftingState) -> dict:
    """Split the user's reply over the drafts, apply it to the ledger and derive the next step."""
    judgement = read_feedback(
        build_llm_client(),
        state["messages"][state["round_start"] :],
        feedback=state["draft_feedback"],
        drafts=state["drafts"],
        plan=state["plan"],
        lead=state["lead"],
        config=load_feedback_config(),
    )
    applied = apply_feedback(
        state["drafts"], state["plan"], judgement, limit=load_plan_config().max_drafts_per_round
    )
    print(f"[node] classify_feedback said {applied.decision}: {applied.verdicts}. Reason: {judgement.reason}")
    return {
        "drafts": applied.drafts,
        "plan": applied.plan,
        "plan_feedback": applied.plan_feedback,
        "verdicts": applied.verdicts,
        "decision": applied.decision,
        "written_now": applied.written_now,
        "notice": applied.notice,
    }


def record_round(state: DraftingState, config: RunnableConfig) -> dict:
    """Write the verdicts of the user's last reply to draft_revisions, one row per draft."""
    if not state["verdicts"]:
        return {}
    thread_id = config["configurable"]["thread_id"]
    rows = [
        revision_row(
            state,
            thread_id,
            number=verdict["number"],
            verdict=verdict["verdict"],
            feedback=verdict["feedback"],
            reply_index=len(state["messages"]) - 1,
            user_reply=state["messages"][-1].removeprefix("User: "),
        )
        for verdict in state["verdicts"]
    ]
    with db.connect() as conn, conn.cursor() as cur:
        written = [draft_db.insert_revision(cur, row) for row in rows]
    print(
        f"[node] record_round wrote {sum(written)} rows ({len(rows)} in total, the rest were written before "
        "the rerun)"
    )
    return {}
