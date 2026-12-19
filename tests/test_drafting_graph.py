from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import typing

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from delivery import conversation
from models import DraftEvidence, DraftSource, LeadType
from models.contact import (
    NO_CONTACTS,
    CardEmail,
    CardPerson,
    CardRelation,
    CompanyProfile,
    ContactSource,
    LeadForContacts,
)
from triggers.interactive_discovery import runner
from triggers.interactive_discovery.drafting import messages, nodes, revisions, slack_conversation
from triggers.interactive_discovery.drafting.feedback import DECISIONS as FEEDBACK_DECISIONS
from triggers.interactive_discovery.drafting.feedback import FeedbackJudgement, SlotVerdict
from triggers.interactive_discovery.drafting.graph import build_graph
from triggers.interactive_discovery.drafting.planner import WRITTEN, AiPlan, AiPlanDraft
from triggers.interactive_discovery.drafting.reply import DECISIONS, ReplyJudgement
from triggers.interactive_discovery.drafting.state import DraftingState, initial_state

NEW_FERN = LeadForContacts(
    lead_id=1289,
    display_name="New Fern Technologies",
    normalized_name="new fern technologies",
    identity_kind="li_id",
    linkedin_company_id="106000010",
    linkedin_slug="newfern-inc",
    domain="newfern-inc.com",
)
TAGWISE = LeadForContacts(
    lead_id=1281,
    display_name="Tagwise Inc.",
    normalized_name="tagwise",
    identity_kind="name",
    linkedin_company_id=None,
    linkedin_slug=None,
    domain=None,
)
SOLENE = LeadForContacts(
    lead_id=1518,
    display_name="Solenē",
    normalized_name="solenē",
    identity_kind="name",
    linkedin_company_id=None,
    linkedin_slug=None,
    domain=None,
)

EMAILS = {
    1289: (
        CardEmail(
            value="contact@newfern-inc.com",
            source=ContactSource.WEBSITE,
            source_url="https://newfern-inc.com/",
            person_name=None,
            email_status=None,
            catch_all=None,
            found_in_google=None,
            quality_score=None,
            other_company=None,
        ),
        CardEmail(
            value="annemarie@newfern-inc.com",
            source=ContactSource.LINKEDIN_EMAIL_SEARCH,
            source_url="https://www.linkedin.com/in/jpdubois",
            person_name="Anne-Marie Dubois",
            email_status="risky",
            catch_all=True,
            found_in_google=None,
            quality_score=60,
            other_company=None,
        ),
    ),
    1281: (),
    1518: (
        CardEmail(
            value="owen.park@rawgraincreative.com",
            source=ContactSource.LINKEDIN_EMAIL_SEARCH,
            source_url=None,
            person_name="Owen Park",
            email_status="risky",
            catch_all=None,
            found_in_google=None,
            quality_score=None,
            other_company="Rawgrain",
        ),
    ),
}


PEOPLE = {
    1289: (
        CardPerson(
            "Noah R.", CardRelation.NOT_MEMBER, None, None, "https://www.linkedin.com/in/noahtaub", None
        ),
        CardPerson(
            "Anne-Marie Dubois",
            CardRelation.MEMBER,
            "Founder & CEO",
            None,
            "https://www.linkedin.com/in/jpdubois",
            None,
        ),
        CardPerson(
            "Singalo Group",
            CardRelation.OTHER_PAGE,
            None,
            None,
            "https://www.linkedin.com/company/singalo-group/",
            None,
        ),
    ),
    1281: (
        CardPerson(
            "Ravi Menon", CardRelation.NOT_LOOKED_UP, None, None, "https://www.linkedin.com/in/kmenon", None
        ),
    ),
    1518: (
        CardPerson(
            "Owen Park",
            CardRelation.MEMBER,
            "Co-Founder",
            None,
            "https://www.linkedin.com/in/owenpark",
            None,
        ),
    ),
}

PROFILES = {
    1289: CompanyProfile(
        website="https://newfern-inc.com",
        employee_count=6,
        employee_count_range="2-10",
        founded_year=2021,
        location="Montreal, CA",
        industries=("Consumer Electronics",),
        phone=None,
        raw={
            "tagline": "Never lose your pet again",
            "description": "New Fern builds a GPS collar tag that pairs with any phone.",
            "specialities": ["pet tracking", "GPS wearables"],
            "employeeCount": 6,
        },
    ),
}

SOURCES = {
    1289: DraftSource(
        score=72,
        analysis="New Fern is building a clip-on GPS tag and asked for a partner to make 1,000 units.",
        quotes_mean="The founder says they are looking for a factory that takes small batches",
        quotes=("we need a partner for 1,000 units",),
        evidence=(
            DraftEvidence(
                signal_id=2733,
                lead_type=LeadType.MENTIONED,
                author="Noah R.",
                role="Producer",
                when="2026-09-21",
                url="https://www.linkedin.com/posts/noahtaub_1",
                text="Had fun testing the @New Fern Technologies tag last night.",
                reposted_author=None,
                reposted_text=None,
            ),
            DraftEvidence(
                signal_id=2720,
                lead_type=LeadType.AUTHOR,
                author="Anne-Marie Dubois",
                role="Founder & CEO @ New Fern Technologies",
                when="2026-09-20",
                url="https://www.linkedin.com/posts/jpdubois_1",
                text="Our GPS collar tag is ready; we need a partner for 1,000 units.",
                reposted_author=None,
                reposted_text=None,
            ),
        ),
    ),
    1281: DraftSource(
        score=67,
        analysis="Tagwise wrapped a Kickstarter.",
        quotes_mean="the campaign just ended",
        quotes=(),
        evidence=(),
    ),
    1518: DraftSource(
        score=61, analysis="Solene is prototyping.", quotes_mean="still prototyping", quotes=(), evidence=()
    ),
}


def _ask(user_words: str, pick: int = 0, form: str = "", **rest) -> AiPlanDraft:
    return AiPlanDraft(
        plan_number=rest.get("plan_number", 0),
        user_words=user_words,
        recipient_user_requested=rest.get("said_to", ""),
        recipient_ai_understood=pick,
        email_user_requested=rest.get("email", ""),
        email_ai_understood=rest.get("email_pick", ""),
        form_user_requested=form,
        emphasis_user_requested=tuple(rest.get("emphasis", ())),
        form_ai_planned=rest.get("form_ai", "" if form else "email"),
        selling_points_ai_planned=tuple(rest.get("selling_points", ("moq",))),
        opening_ai_planned=rest.get("opening", 0),
        reason_ai_planned=rest.get("reason", ""),
    )


def _said(*drafts: AiPlanDraft, count: int = 0, count_words: str = "") -> AiPlan:
    return AiPlan(
        count_user_requested=count,
        count_user_words=count_words,
        drafts=drafts,
        language_user_requested="",
        tone_user_requested="",
        unsupported=(),
    )


NOTHING_SAID = _said(_ask(""))


@pytest.fixture
def script():
    return {
        "_reads": [],
        "_knowledge": [],
        "_judged": [],
        "_revisions": [],
        "_ledgers": [],
        "_written": [],
        "_feedback": {},
        "_rows": [],
    }


@pytest.fixture
def app(monkeypatch, script):

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return contextlib.nullcontext(None)

    leads = {lead.lead_id: lead for lead in (NEW_FERN, TAGWISE, SOLENE)}

    def fake_contact_inputs(cur, lead_ids):
        return {i: (leads[i], []) for i in lead_ids if i in leads}

    def fake_card_contacts(cur, lead_ids):
        return {
            i: dataclasses.replace(NO_CONTACTS, emails=EMAILS.get(i, ()), people=PEOPLE.get(i, ()))
            for i in lead_ids
        }

    def fake_read_plan(client, lines, lead, knowledge, *, feedback, previous, drafts, plan, config):
        script["_reads"].append(list(lines))
        script["_knowledge"].append(knowledge)
        script["_revisions"].append((feedback, [dict(d) for d in previous]))
        script["_ledgers"].append({k: v["status"] for k, v in drafts.items()})
        return script.get(lines[-1].removeprefix("User: "), NOTHING_SAID)

    monkeypatch.setattr(nodes.db, "connect", lambda *a, **k: FakeConn())
    monkeypatch.setattr(nodes.contacts_db, "contact_inputs", fake_contact_inputs)
    monkeypatch.setattr(
        nodes.contacts_db, "latest_profiles", lambda cur, ids: {i: PROFILES[i] for i in ids if i in PROFILES}
    )
    monkeypatch.setattr(nodes.lead_db, "draft_source", lambda cur, lead_id: SOURCES.get(lead_id))
    monkeypatch.setattr(nodes, "card_contacts", fake_card_contacts)

    def fake_read_decision(client, lines, *, feedback, config):
        script["_judged"].append(feedback)
        decision = {"that works": "approve", "never mind": "cancel"}.get(feedback, "revise")
        return ReplyJudgement(decision=decision, reason="test script")

    monkeypatch.setattr(nodes, "read_ai_plan", fake_read_plan)
    monkeypatch.setattr(nodes, "read_decision", fake_read_decision)
    monkeypatch.setattr(nodes, "build_llm_client", lambda: None)

    def fake_write_one(client, slot, plan, lead, knowledge, entry, config):
        script["_written"].append((slot.number, entry["status"], entry["feedback"], entry["text"]))
        version = entry["version"] + 1
        text = f"draft {slot.number} version {version} ({slot.form})" + (
            f" revised as asked: {entry['feedback']}" if entry["feedback"] else ""
        )
        return {
            **entry,
            "status": WRITTEN,
            "version": version,
            "plan_version": slot.plan_version,
            "text": text,
            "feedback": "",
            "problems": [],
        }

    def fake_read_feedback(client, lines, *, feedback, drafts, plan, lead, config):
        return script["_feedback"].get(feedback, _judged())

    def fake_insert(cur, row):
        key = (row.thread_id, row.reply_index, row.slot_number)
        if any((r.thread_id, r.reply_index, r.slot_number) == key for r in script["_rows"]):
            return False
        script["_rows"].append(row)
        return True

    monkeypatch.setattr(nodes, "write_one", fake_write_one)
    monkeypatch.setattr(nodes, "read_feedback", fake_read_feedback)
    monkeypatch.setattr(nodes.draft_db, "insert_revision", fake_insert)
    return build_graph(InMemorySaver())


def _judged(*slots: SlotVerdict, add=(), cancel=False, round_plan="", round_content="") -> FeedbackJudgement:
    return FeedbackJudgement(
        cancel=cancel,
        slots=slots,
        add=tuple(add),
        round_plan_change=round_plan,
        round_content_change=round_content,
        reason="test script",
    )


def _config(lead_id: int) -> dict:
    return {"configurable": {"thread_id": f"draft:C0TESTCHAN1:lead{lead_id}"}}


def test_initial_state_covers_every_field():
    assert set(initial_state(1289, "")) == set(typing.get_type_hints(DraftingState))


def test_initial_state_for_a_mention_keeps_the_line_twice():
    assert initial_state(1289, "write them an email") == {
        "messages": ["User: write them an email"],
        "lead_id": 1289,
        "lead": {},
        "knowledge": {},
        "request": "write them an email",
        "round_start": 0,
        "ai_plan": {},
        "plan": {},
        "plan_feedback": "",
        "decision": "",
        "drafts": {},
        "draft_feedback": "",
        "written_now": [],
        "verdicts": [],
        "notice": "",
    }
    assert initial_state(1289, "") == {
        "messages": [],
        "lead_id": 1289,
        "lead": {},
        "knowledge": {},
        "request": "",
        "round_start": 0,
        "ai_plan": {},
        "plan": {},
        "plan_feedback": "",
        "decision": "",
        "drafts": {},
        "draft_feedback": "",
        "written_now": [],
        "verdicts": [],
        "notice": "",
    }


def test_a_given_request_skips_the_first_question(app, script):
    script["write them an email"] = _said(_ask("write them an email", 1, "email"))

    result = app.invoke(initial_state(1289, "write them an email"), _config(1289))

    assert result["__interrupt__"][0].value["kind"] == "drafting_plan"
    assert result["lead"]["display_name"] == "New Fern Technologies"
    assert result["messages"] == ["User: write them an email"]
    assert result["ai_plan"]["drafts"][0]["form_user_requested"] == "email"
    (slot,) = result["plan"]["slots"]
    assert (slot["recipient"], slot["form"], slot["address"]) == (None, "email", "contact@newfern-inc.com")
    assert script["_reads"] == [["User: write them an email"]]
    assert app.get_state(_config(1289)).next == ("await_plan",)


def test_start_stops_at_the_first_question_with_this_companys_emails(app):
    result = app.invoke(initial_state(1289, ""), _config(1289))

    payload = result["__interrupt__"][0].value
    assert payload["kind"] == "drafting_request"
    assert payload["question"] == (
        "What outreach should I write for New Fern Technologies? You can ask for several at once (up to 4). "
        "Say as much or as little as you like for each; I decide whatever you leave out.\n"
        "\n"
        "People and addresses:\n"
        "1. New Fern Technologies, the company itself (addressed to their team)\n"
        "   email 1-1 contact@newfern-inc.com: published on the company website, not verified separately\n"
        "2. Noah R. (not from this company, only mentioned it in a post; still worth reaching)\n"
        "3. Anne-Marie Dubois (Founder & CEO; works at this company)\n"
        "   email 3-1 annemarie@newfern-inc.com: delivery not certain; "
        "the domain accepts mail for any address, so nothing confirms this mailbox is in use; quality score "
        "60 / 100\n"
        "4. Singalo Group (posted by another organisation, not this company; still worth reaching)\n"
        "\n"
        "Four formats are available: email, LinkedIn message, LinkedIn connection note "
        "(a note is at most 300 characters; a message may not arrive if you are not connected yet, a note "
        "always does), "
        "and an article (not addressed to a person; it applies our selling points to this company).\n"
        "\n"
        'You can answer like this: "email no. 2 and stress the low MOQ, plus an article on small-batch '
        'production". '
        'To pick an address, give its number, for example "send it to 1-1". '
        'Anything without a recipient goes to no. 1, the company itself. You can also reply "you decide".'
    )

    snapshot = app.get_state(_config(1289))
    assert runner.conversation_status(snapshot) == conversation.WAITING
    assert snapshot.next == ("ask_request",)
    assert snapshot.values["lead"] == {
        "display_name": "New Fern Technologies",
        "emails": [
            {
                "value": "contact@newfern-inc.com",
                "source": "website",
                "person_name": None,
                "email_status": None,
                "catch_all": None,
                "quality_score": None,
            },
            {
                "value": "annemarie@newfern-inc.com",
                "source": "linkedin_email_search",
                "person_name": "Anne-Marie Dubois",
                "email_status": "risky",
                "catch_all": True,
                "quality_score": 60,
            },
        ],
        "people": [
            {
                "name": "Noah R.",
                "relation": "not_member",
                "position": None,
                "profile_url": "https://www.linkedin.com/in/noahtaub",
            },
            {
                "name": "Anne-Marie Dubois",
                "relation": "member",
                "position": "Founder & CEO",
                "profile_url": "https://www.linkedin.com/in/jpdubois",
            },
            {
                "name": "Singalo Group",
                "relation": "other_page",
                "position": None,
                "profile_url": "https://www.linkedin.com/company/singalo-group/",
            },
        ],
    }


def test_reply_is_recorded_with_its_question(app, script):
    script["email no. 3 and stress MOQ 300"] = _said(
        _ask("email no. 3 and stress MOQ 300", 3, "email", emphasis=("MOQ 300",))
    )
    first = app.invoke(initial_state(1289, ""), _config(1289))
    question = first["__interrupt__"][0].value["question"]

    result = app.invoke(Command(resume="email no. 3 and stress MOQ 300"), _config(1289))

    assert result["__interrupt__"][0].value["kind"] == "drafting_plan"
    assert result["messages"] == [f"AI: {question}", "User: email no. 3 and stress MOQ 300"]
    assert result["request"] == "email no. 3 and stress MOQ 300"
    assert runner.conversation_status(app.get_state(_config(1289))) == conversation.WAITING


def test_no_email_still_offers_all_four_forms(app):
    result = app.invoke(initial_state(1281, ""), _config(1281))

    question = result["__interrupt__"][0].value["question"]
    assert question == (
        "What outreach should I write for Tagwise Inc.? You can ask for several at once (up to 4). "
        "Say as much or as little as you like for each; I decide whatever you leave out.\n"
        "\n"
        "People and addresses:\n"
        "1. Tagwise Inc., the company itself (addressed to their team)\n"
        "2. Ravi Menon (headline names this company; current job not verified yet)\n"
        "\n"
        "Four formats are available: email, LinkedIn message, LinkedIn connection note "
        "(a note is at most 300 characters; a message may not arrive if you are not connected yet, a note "
        "always does), "
        "and an article (not addressed to a person; it applies our selling points to this company).\n"
        "No email was found for this company. An email can still be written; you will need to find the "
        "address before sending.\n"
        "\n"
        'You can answer like this: "email no. 2 and stress the low MOQ, plus an article on small-batch '
        'production". '
        'Anything without a recipient goes to no. 1, the company itself. You can also reply "you decide".'
    )


def test_another_companys_email_is_not_offered(app):
    result = app.invoke(initial_state(1518, ""), _config(1518))

    question = result["__interrupt__"][0].value["question"]
    assert "rawgraincreative" not in question
    assert "No email was found for this company" in question
    assert app.get_state(_config(1518)).values["lead"]["emails"] == []


def test_retrieve_knowledge_collects_what_drafting_needs(app):
    app.invoke(initial_state(1289, ""), _config(1289))

    knowledge = app.get_state(_config(1289)).values["knowledge"]
    assert knowledge["profile"] == {
        "website": "https://newfern-inc.com",
        "employee_count_range": "2-10",
        "founded_year": 2021,
        "location": "Montreal, CA",
        "industries": ["Consumer Electronics"],
        "tagline": "Never lose your pet again",
        "description": "New Fern builds a GPS collar tag that pairs with any phone.",
        "specialities": ["pet tracking", "GPS wearables"],
    }
    assert knowledge["assessment"] == {
        "score": 72,
        "analysis": "New Fern is building a clip-on GPS tag and asked for a partner to make 1,000 units.",
        "quotes_mean": "The founder says they are looking for a factory that takes small batches",
        "quotes": ["we need a partner for 1,000 units"],
    }
    assert [(e["signal_id"], e["lead_type"], e["first_person"]) for e in knowledge["evidence"]] == [
        (2733, "mentioned", False),
        (2720, "author", True),
    ]
    assert (
        knowledge["evidence"][1]["text"] == "Our GPS collar tag is ready; we need a partner for 1,000 units."
    )
    assert knowledge["facts"]["moq"]["value"] == 300
    assert [note["key"] for note in knowledge["avoid"]] == [
        "third-party-evidence-no-fake-coincidence",
        "our-numbers-only-from-facts",
        "no-lead-time-or-sample-cost-promises",
    ]
    assert {note["scope"] for note in knowledge["avoid"]} == {"draft"}


def test_a_company_never_profiled_gets_an_empty_profile(app):
    app.invoke(initial_state(1281, ""), _config(1281))

    knowledge = app.get_state(_config(1281)).values["knowledge"]
    assert knowledge["profile"] == {}
    assert knowledge["evidence"] == []
    assert knowledge["assessment"]["score"] == 67


def test_retrieve_knowledge_runs_once_even_after_the_reply(app, monkeypatch, script):
    calls = []
    real = nodes.contacts_db.contact_inputs

    def counting(cur, lead_ids):
        calls.append(list(lead_ids))
        return real(cur, lead_ids)

    monkeypatch.setattr(nodes.contacts_db, "contact_inputs", counting)

    script["a LinkedIn message for no. 3"] = _said(
        _ask("a LinkedIn message for no. 3", 3, "linkedin_message")
    )

    app.invoke(initial_state(1289, ""), _config(1289))
    app.invoke(Command(resume="a LinkedIn message for no. 3"), _config(1289))

    assert calls == [[1289]]


@pytest.mark.parametrize("reply", ["go ahead", "you decide"])
def test_a_vague_reply_goes_on_without_asking(app, reply):
    app.invoke(initial_state(1289, ""), _config(1289))

    result = app.invoke(Command(resume=reply), _config(1289))

    assert result["__interrupt__"][0].value["kind"] == "drafting_plan"
    assert [d["user_words"] for d in result["ai_plan"]["drafts"]] == [""]


def test_an_unknown_person_does_not_stop_the_graph(app, script):
    first = _ask("email no. 3", 3, "email")
    mike = _ask("a LinkedIn message for Mike", -1, "linkedin_message", said_to="Mike")
    script["email no. 3, and a LinkedIn message for Mike"] = _said(first, mike)
    app.invoke(initial_state(1289, ""), _config(1289))

    result = app.invoke(Command(resume="email no. 3, and a LinkedIn message for Mike"), _config(1289))

    assert result["__interrupt__"][0].value["kind"] == "drafting_plan"
    assert [d["recipient_ai_understood"] for d in result["ai_plan"]["drafts"]] == [3, -1]
    assert len(script["_reads"]) == 1


def test_plan_drafts_sees_the_knowledge(app, script):
    app.invoke(initial_state(1289, "go ahead"), _config(1289))

    (knowledge,) = script["_knowledge"]
    assert [e["signal_id"] for e in knowledge["evidence"]] == [2733, 2720]
    assert knowledge["facts"]["moq"]["value"] == 300


@pytest.mark.parametrize(
    ("email", "expected"),
    [
        (
            {
                "value": "a@x.com",
                "source": "linkedin_email_search",
                "person_name": None,
                "email_status": "unknown",
                "catch_all": None,
                "quality_score": None,
            },
            'a@x.com: provider says "unknown"',
        ),
        (
            {
                "value": "a@x.com",
                "source": "linkedin_email_search",
                "person_name": "Ravi Menon",
                "email_status": None,
                "catch_all": None,
                "quality_score": None,
            },
            "a@x.com (Ravi Menon's): found on a LinkedIn profile, the provider gave no confidence",
        ),
    ],
    ids=["unseen-status", "no-trust-at-all"],
)
def test_email_brief_rare_cases(email, expected):
    assert nodes._email_brief(email) == expected


def test_unknown_lead_stops_before_asking(app):
    with pytest.raises(ValueError, match="id=999999"):
        app.invoke(initial_state(999999, ""), _config(999999))


_REPOST_URL = "https://www.linkedin.com/posts/activity-7000000000000000001-aBc1"
_CARD_PEOPLE = (
    CardPerson(
        "Noah R.",
        CardRelation.NOT_MEMBER,
        None,
        None,
        "https://www.linkedin.com/in/noahtaub",
        "https://www.linkedin.com/posts/noahtaub_1",
    ),
    CardPerson(
        "Anne-Marie Dubois",
        CardRelation.MEMBER,
        "Founder & CEO",
        None,
        "https://www.linkedin.com/in/jpdubois",
        _REPOST_URL,
    ),
    CardPerson(
        "Singalo Group",
        CardRelation.OTHER_PAGE,
        None,
        None,
        "https://www.linkedin.com/company/singalo-group/",
        _REPOST_URL,
    ),
)


def _post(author: str, lead_type: LeadType, url: str) -> DraftEvidence:
    return DraftEvidence(
        signal_id=1,
        lead_type=lead_type,
        author=author,
        role="",
        when="2026-09-20",
        url=url,
        text="…",
        reposted_author=None,
        reposted_text=None,
    )


@pytest.mark.parametrize(
    ("post", "own"),
    [
        (_post("Dana Lee", LeadType.AUTHOR, "u"), True),
        (_post("Anne-Marie Dubois", LeadType.REPOST_MENTIONED, _REPOST_URL), True),
        (_post("Noah R.", LeadType.MENTIONED, "https://www.linkedin.com/posts/noahtaub_1"), False),
        (_post("Singalo Group", LeadType.MENTIONED, _REPOST_URL), False),
        (_post("Someone Else", LeadType.MENTIONED, _REPOST_URL), False),
    ],
    ids=["author-channel", "member-repost", "not-member", "other-page-same-url", "not-on-card"],
)
def test_own_voice_is_judged_against_the_card(post, own):
    assert nodes._is_own_voice(post, _CARD_PEOPLE) is own


def test_a_restarted_round_only_reads_its_own_words(app, script):
    first = app.invoke(initial_state(1289, "write three: email no. 3, and one more for Mike"), _config(1289))
    first_plan = first["__interrupt__"][0].value["question"]
    app.invoke(Command(resume="never mind"), _config(1289))
    assert runner.conversation_status(app.get_state(_config(1289))) == conversation.ENDED

    result = app.invoke(initial_state(1289, "a connection note for no. 3"), _config(1289))

    assert result["messages"][:3] == [
        "User: write three: email no. 3, and one more for Mike",
        f"AI: {first_plan}",
        "User: never mind",
    ]
    assert result["messages"][3:] == ["User: a connection note for no. 3"]
    assert result["round_start"] == 3
    assert script["_reads"][-1] == ["User: a connection note for no. 3"]
    assert result["decision"] == ""


def _to_the_plan(app, script) -> str:
    script["email no. 3"] = _said(_ask("email no. 3", 3, "email"))
    result = app.invoke(initial_state(1289, "email no. 3"), _config(1289))
    return result["__interrupt__"][0].value["question"]


def test_the_plan_is_sent_and_recorded(app, script):
    plan = _to_the_plan(app, script)
    assert plan.startswith(
        "OK, 1 for New Fern Technologies:\nDraft 1: email, sent to annemarie@newfern-inc.com"
    )
    assert plan.endswith('Reply "go ahead" when it looks right, or "never mind" to stop.')

    result = app.invoke(Command(resume="never mind"), _config(1289))

    assert result["messages"] == ["User: email no. 3", f"AI: {plan}", "User: never mind"]
    assert script["_judged"] == ["never mind"]


def test_cancel_at_the_plan_ends_the_round(app, script):
    _to_the_plan(app, script)

    result = app.invoke(Command(resume="never mind"), _config(1289))

    assert "__interrupt__" not in result
    assert (result["decision"], result["plan_feedback"]) == ("cancel", "")
    assert runner.conversation_status(app.get_state(_config(1289))) == conversation.ENDED


def test_approve_writes_and_stops_at_the_drafts(app, script):
    _to_the_plan(app, script)

    result = app.invoke(Command(resume="that works"), _config(1289))

    assert app.get_state(_config(1289)).next == ("await_write",)
    assert result["written_now"] == [1]
    assert result["drafts"]["1"]["status"] == "written"
    question = result["__interrupt__"][0].value
    assert question["kind"] == "drafting_write"
    assert question["question"].startswith("Draft 1 · email, sent to annemarie@newfern-inc.com → ")
    assert "draft 1 version 1 (email)" in question["question"]


def test_a_revision_goes_back_and_plans_again(app, script):
    plan = _to_the_plan(app, script)
    script["make draft 1 a LinkedIn message"] = _said(
        _ask("email no. 3", 3, "linkedin_message", plan_number=1)
    )

    result = app.invoke(Command(resume="make draft 1 a LinkedIn message"), _config(1289))

    assert script["_reads"][-1] == [
        "User: email no. 3",
        f"AI: {plan}",
        "User: make draft 1 a LinkedIn message",
    ]
    new_plan = result["__interrupt__"][0].value["question"]
    assert "Draft 1: LinkedIn message" in new_plan
    assert (result["decision"], result["plan_feedback"]) == ("revise", "make draft 1 a LinkedIn message")
    assert app.get_state(_config(1289)).next == ("await_plan",)
    (first_feedback, first_previous), (feedback, previous) = script["_revisions"]
    assert (first_feedback, first_previous) == ("", [])
    assert feedback == "make draft 1 a LinkedIn message"
    assert [(d["plan_number"], d["user_words"], d["form_user_requested"]) for d in previous] == [
        (1, "email no. 3", "email")
    ]


def test_an_empty_plan_cannot_be_approved(monkeypatch):
    monkeypatch.setattr(nodes, "build_llm_client", lambda: None)
    monkeypatch.setattr(
        nodes, "read_decision", lambda *a, **k: ReplyJudgement(decision="approve", reason="test script")
    )

    out = nodes.classify_plan_reply(
        {"messages": ["User: go ahead"], "round_start": 0, "plan_feedback": "go ahead", "plan": {"slots": []}}
    )

    assert out == {"decision": "revise"}


def test_the_decision_values_and_the_branch_table_are_one_set():
    app = build_graph(InMemorySaver())
    ends = app.builder.branches["classify_plan_reply"]["route_plan_reply"].ends

    assert set(DECISIONS) == set(ends)


FOUR = (
    "write four: email no. 3, a connection note for no. 2, an email to the website address, and an article "
    "about small batches"
)
AM_MAIL = _ask("email no. 3", 3, "email")
NOAH_NOTE = _ask("a connection note for no. 2", 2, "linkedin_note")
SITE_MAIL = _ask("an email to the website address", 1, "email")
ARTICLE = _ask("an article about small batches", 0, "article", emphasis=("small batches",))
FIVE_THINGS = (
    "Draft 1 is good. Drop draft 2. Make draft 3 a LinkedIn message to no. 3. Make draft 4 shorter. And a "
    "note for no. 4 as well"
)


def _numbered(draft: AiPlanDraft, number: int) -> AiPlanDraft:
    return dataclasses.replace(draft, plan_number=number)


def _to_the_first_drafts(app, script) -> dict:
    script[FOUR] = _said(AM_MAIL, NOAH_NOTE, SITE_MAIL, ARTICLE)
    script["make draft 2 a LinkedIn message"] = _said(
        _numbered(AM_MAIL, 1),
        _numbered(dataclasses.replace(NOAH_NOTE, form_user_requested="linkedin_message"), 2),
        _numbered(SITE_MAIL, 3),
        _numbered(ARTICLE, 4),
    )
    app.invoke(initial_state(1289, ""), _config(1289))
    app.invoke(Command(resume=FOUR), _config(1289))
    app.invoke(Command(resume="make draft 2 a LinkedIn message"), _config(1289))
    return app.invoke(Command(resume="that works"), _config(1289))


def test_the_whole_round_from_plan_to_final_drafts(app, script):
    first = _to_the_first_drafts(app, script)

    assert [(s["number"], s["plan_version"]) for s in first["plan"]["slots"]] == [
        (1, 1),
        (2, 2),
        (3, 1),
        (4, 1),
    ]
    assert first["written_now"] == [1, 2, 3, 4]
    assert {k: (e["status"], e["version"]) for k, e in first["drafts"].items()} == {
        str(n): ("written", 1) for n in range(1, 5)
    }
    assert script["_rows"] == []

    script["_feedback"][FIVE_THINGS] = _judged(
        SlotVerdict(1, "approve", "", ""),
        SlotVerdict(2, "drop", "", ""),
        SlotVerdict(3, "change", "make it a LinkedIn message to no. 3", ""),
        SlotVerdict(4, "change", "", "shorter"),
        add=("a note for no. 4 as well",),
    )
    script[FIVE_THINGS] = _said(
        _numbered(AM_MAIL, 1),
        _numbered(_ask("make draft 3 a LinkedIn message to no. 3", 3, "linkedin_message"), 3),
        _numbered(ARTICLE, 4),
        _ask("a note for no. 4 as well", 4, "linkedin_note"),
    )
    replanned = app.invoke(Command(resume=FIVE_THINGS), _config(1289))

    assert app.get_state(_config(1289)).next == ("await_plan",)
    feedback, previous = script["_revisions"][-1]
    assert feedback == "Draft 3: make it a LinkedIn message to no. 3\nAdd one more: a note for no. 4 as well"
    assert [d["plan_number"] for d in previous] == [1, 2, 3, 4]
    assert script["_ledgers"][-1] == {"1": "approved", "2": "dropped", "3": "replan", "4": "rewrite"}
    assert [(s["number"], s["plan_version"]) for s in replanned["plan"]["slots"]] == [
        (1, 1),
        (3, 2),
        (4, 1),
        (5, 1),
    ]
    assert {k: e["status"] for k, e in replanned["drafts"].items()} == {
        "1": "approved",
        "2": "dropped",
        "3": "planned",
        "4": "rewrite",
        "5": "planned",
    }
    assert replanned["drafts"]["4"]["feedback"] == "shorter"
    plan = replanned["__interrupt__"][0].value["question"]
    assert plan.startswith(
        "Updated. The plan for this round:\nDraft 1 (final, untouched): email, sent to "
        "annemarie@newfern-inc.com"
    )
    for mark in (
        "Draft 3 (plan changed)",
        "Draft 4 (plan unchanged, text revised as you asked)",
        "Draft 5 (new)",
        "Dropped: draft 2",
    ):
        assert mark in plan

    second = app.invoke(Command(resume="that works"), _config(1289))

    assert second["written_now"] == [3, 4, 5]
    assert [w[:3] for w in script["_written"][-3:]] == [
        (3, "planned", ""),
        (4, "rewrite", "shorter"),
        (5, "planned", ""),
    ]
    assert {k: (e["status"], e["version"], e["plan_version"]) for k, e in second["drafts"].items()} == {
        "1": ("approved", 1, 1),
        "2": ("dropped", 1, 2),
        "3": ("written", 2, 2),
        "4": ("written", 2, 1),
        "5": ("written", 1, 1),
    }
    drafts_text = second["__interrupt__"][0].value["question"]
    assert drafts_text.startswith("Draft 3 · LinkedIn message → Anne-Marie Dubois")
    assert "Overview: Final: draft 1; Dropped: draft 2" in drafts_text

    script["_feedback"]["draft 4 is still too long. The rest are fine"] = _judged(
        SlotVerdict(3, "approve", "", ""),
        SlotVerdict(4, "change", "", "still too long"),
        SlotVerdict(5, "approve", "", ""),
    )
    plans_before = len(script["_reads"])
    third = app.invoke(Command(resume="draft 4 is still too long. The rest are fine"), _config(1289))

    assert len(script["_reads"]) == plans_before
    assert third["written_now"] == [4]
    assert third["drafts"]["4"]["version"] == 3

    script["_feedback"]["add a line to draft 1 that the firmware can be customised"] = _judged(
        SlotVerdict(1, "change", "", "add a line that the firmware can be customised")
    )
    fourth = app.invoke(
        Command(resume="add a line to draft 1 that the firmware can be customised"), _config(1289)
    )

    assert script["_written"][-1][:3] == (1, "rewrite", "add a line that the firmware can be customised")
    assert fourth["written_now"] == [1]
    assert (fourth["drafts"]["1"]["status"], fourth["drafts"]["1"]["version"]) == ("written", 2)
    assert (fourth["drafts"]["4"]["status"], fourth["drafts"]["4"]["version"]) == ("written", 3)
    assert "Waiting for you: draft 4" in fourth["__interrupt__"][0].value["question"]

    script["_feedback"]["all good"] = _judged(
        SlotVerdict(1, "approve", "", ""), SlotVerdict(4, "approve", "", "")
    )
    done = app.invoke(Command(resume="all good"), _config(1289))

    assert "__interrupt__" not in done
    assert done["decision"] == "done"
    assert runner.conversation_status(app.get_state(_config(1289))) == conversation.ENDED
    assert messages.render_ended(done)["text"] == (
        "4 final:\n"
        "Draft 1 email → Anne-Marie Dubois (version 2)\n"
        "Draft 3 LinkedIn message → Anne-Marie Dubois (version 2)\n"
        "Draft 4 article → New Fern Technologies (version 3)\n"
        "Draft 5 LinkedIn connection note → Singalo Group (version 1)\n"
        "The full texts are in the messages above; copy and send them. To write more, @ me in this thread."
    )

    assert [
        (r.reply_index, r.slot_number, r.draft_version, r.plan_version, r.verdict) for r in script["_rows"]
    ] == [
        (7, 1, 1, 1, "approved"),
        (7, 2, 1, 2, "dropped"),
        (7, 3, 1, 1, "replan"),
        (7, 4, 1, 1, "rewrite"),
        (11, 3, 2, 2, "approved"),
        (11, 4, 2, 1, "rewrite"),
        (11, 5, 1, 1, "approved"),
        (13, 1, 1, 1, "rewrite"),
        (15, 1, 2, 1, "approved"),
        (15, 4, 3, 1, "approved"),
    ]
    row = script["_rows"][2]
    assert (row.thread_id, row.lead_id, row.form, row.recipient_name, row.address) == (
        "draft:C0TESTCHAN1:lead1289",
        1289,
        "email",
        None,
        "contact@newfern-inc.com",
    )
    assert (row.feedback, row.user_reply) == ("make it a LinkedIn message to no. 3", FIVE_THINGS)
    assert row.text == "draft 3 version 1 (email)"
    assert done["messages"][7] == f"User: {FIVE_THINGS}"


def test_unmentioned_drafts_are_asked_about_again(app, script):
    _to_the_first_drafts(app, script)
    script["_feedback"]["draft 1 is good"] = _judged(SlotVerdict(1, "approve", "", ""))
    written_before = len(script["_written"])

    result = app.invoke(Command(resume="draft 1 is good"), _config(1289))

    assert app.get_state(_config(1289)).next == ("await_write",)
    assert len(script["_written"]) == written_before
    question = result["__interrupt__"][0].value["question"]
    assert question.startswith("Still waiting for you on: draft 2, draft 3, draft 4 (texts are above).")
    assert "draft 1 version 1" not in question


def test_cancel_after_seeing_the_drafts_records_them(app, script):
    _to_the_first_drafts(app, script)
    script["_feedback"]["never mind"] = _judged(cancel=True)

    result = app.invoke(Command(resume="never mind"), _config(1289))

    assert result["decision"] == "cancel"
    assert messages.render_ended(result) == {"text": messages.CANCELLED_TEXT}
    assert [(r.slot_number, r.verdict) for r in script["_rows"]] == [(n, "cancelled") for n in range(1, 5)]


def test_record_round_twice_writes_once(app, script):
    _to_the_first_drafts(app, script)
    state = dict(app.get_state(_config(1289)).values)
    state.update(
        messages=state["messages"] + ["User: draft 1 is good"],
        draft_feedback="draft 1 is good",
        verdicts=[{"number": 1, "verdict": "approved", "feedback": ""}],
    )

    nodes.record_round(state, _config(1289))
    nodes.record_round(state, _config(1289))

    assert [(r.reply_index, r.slot_number) for r in script["_rows"]] == [(6, 1)]


def test_the_feedback_decisions_and_the_branch_table_are_one_set():
    app = build_graph(InMemorySaver())
    ends = app.builder.branches["record_round"]["route_feedback"].ends

    assert set(FEEDBACK_DECISIONS) == set(ends)
    assert slack_conversation._BEFORE_INTERRUPT["await_write"] == "write_draft"


def test_nothing_left_to_write_says_so():
    empty_plan = {"slots": [], "language": "English", "tone": "", "unsupported": [], "notes": []}
    approved = {
        "status": "approved",
        "version": 1,
        "plan_version": 1,
        "text": "x",
        "feedback": "",
        "problems": [],
    }
    text = messages.drafts_text(
        {
            "plan": empty_plan | {"ai_plans_all": False},
            "drafts": {"1": approved},
            "written_now": [],
            "notice": "",
            "lead": {"display_name": "New Fern Technologies"},
        }
    )

    assert text.startswith("Nothing left to write this round.\n\nOverview: Final: draft 1")


def test_a_dropped_draft_comes_back_with_its_number_after_seeing_the_drafts(app, script):
    _to_the_first_drafts(app, script)
    script["_feedback"]["drop draft 2"] = _judged(SlotVerdict(2, "drop", "", ""))
    script["_feedback"]["keep draft 2 after all"] = _judged(SlotVerdict(2, "change", "", ""))
    app.invoke(Command(resume="drop draft 2"), _config(1289))
    written_before = len(script["_written"])

    result = app.invoke(Command(resume="keep draft 2 after all"), _config(1289))

    assert result["drafts"]["2"]["status"] == "written"
    assert [s["number"] for s in result["plan"]["slots"]] == [1, 2, 3, 4]
    assert result["written_now"] == [2]
    assert len(script["_written"]) == written_before
    question = result["__interrupt__"][0].value["question"]
    assert question.startswith("Draft 2 · LinkedIn message → Noah R.")
    assert "draft 2 version 1 (linkedin_message)" in question
    assert [(r.slot_number, r.verdict) for r in script["_rows"]] == [(2, "dropped")]


def test_cancel_at_a_replanned_plan_records_the_drafts_still_waiting(app, script):
    _to_the_first_drafts(app, script)
    script["_feedback"]["make draft 1 a LinkedIn message"] = _judged(
        SlotVerdict(1, "change", "make it a LinkedIn message", "")
    )
    script["make draft 1 a LinkedIn message"] = _said(
        _numbered(dataclasses.replace(AM_MAIL, form_user_requested="linkedin_message"), 1),
        _numbered(dataclasses.replace(NOAH_NOTE, form_user_requested="linkedin_message"), 2),
        _numbered(SITE_MAIL, 3),
        _numbered(ARTICLE, 4),
    )
    app.invoke(Command(resume="make draft 1 a LinkedIn message"), _config(1289))
    assert app.get_state(_config(1289)).next == ("await_plan",)

    result = app.invoke(Command(resume="never mind"), _config(1289))

    assert result["decision"] == "cancel"
    assert runner.conversation_status(app.get_state(_config(1289))) == conversation.ENDED
    assert [(r.slot_number, r.verdict, r.user_reply) for r in script["_rows"]] == [
        (1, "replan", "make draft 1 a LinkedIn message"),
        (2, "cancelled", "never mind"),
        (3, "cancelled", "never mind"),
        (4, "cancelled", "never mind"),
    ]


def test_drafts_left_waiting_too_long_are_marked_abandoned(app, script):
    _to_the_first_drafts(app, script)
    snapshot = app.get_state(_config(1289))
    stopped = dt.datetime.fromisoformat(snapshot.created_at)
    thread = _config(1289)["configurable"]["thread_id"]

    rows = revisions.sweep(app, [thread], now=stopped + dt.timedelta(days=8), after_days=7)
    soon = revisions.sweep(app, [thread], now=stopped + dt.timedelta(days=6), after_days=7)
    again = revisions.sweep(app, [thread], now=stopped + dt.timedelta(days=9), after_days=7)

    assert [(r.slot_number, r.draft_version, r.verdict, r.reply_index, r.user_reply) for r in rows] == [
        (n, 1, "abandoned", 6, "") for n in range(1, 5)
    ]
    assert soon == []
    assert [(r.reply_index, r.slot_number) for r in again] == [(r.reply_index, r.slot_number) for r in rows]

    script["_feedback"]["all good"] = _judged(*(SlotVerdict(n, "approve", "", "") for n in range(1, 5)))
    app.invoke(Command(resume="all good"), _config(1289))
    assert {r.reply_index for r in script["_rows"]} == {7}
    later = app.get_state(_config(1289))
    assert revisions.sweep(app, [thread], now=stopped + dt.timedelta(days=30), after_days=7) == []
    assert later.next == ()
