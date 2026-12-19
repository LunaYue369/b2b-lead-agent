from __future__ import annotations

import contextlib
import dataclasses

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from delivery import conversation
from delivery.conversation import Inbound
from triggers.harvest import DiscoveryBusy
from triggers.interactive_discovery import runner as runner_module
from triggers.interactive_discovery.budget import MonthlyCapReached
from triggers.interactive_discovery.drafting import messages as draft_messages
from triggers.interactive_discovery.drafting import nodes as draft_nodes
from triggers.interactive_discovery.drafting import slack_conversation as draft_conversation
from triggers.interactive_discovery.drafting.graph import build_graph as build_draft_graph
from triggers.interactive_discovery.drafting.planner import (
    drafts_after_plan,
    finalize_plan,
    load_plan_config,
    plan_to_state,
)
from triggers.interactive_discovery.query import messages as query_messages
from triggers.interactive_discovery.query import nodes, slack_conversation
from triggers.interactive_discovery.query.graph import build_graph
from triggers.interactive_discovery.query.planner import PlanDraft
from triggers.interactive_discovery.query.reply import ReplyJudgement
from triggers.interactive_discovery.query.state import InteractiveState, initial_state

BOT = "U0TESTBOT01"
USER = "U0TESTUSER1"
CHANNEL = "C0TESTCHAN1"
ROOT_TS = "1790126036.992409"


def _event(text, *, ts=ROOT_TS, thread_ts=None, **extra) -> dict:
    event = {"type": "message", "channel": CHANNEL, "user": USER, "text": text, "ts": ts}
    if thread_ts:
        event["thread_ts"] = thread_ts
    return event | extra


def _inbound(text, *, ts=ROOT_TS, thread_ts="", mentioned=False, edited_ts="") -> Inbound:
    return Inbound(
        channel=CHANNEL,
        ts=ts,
        thread_ts=thread_ts,
        user=USER,
        text=text,
        mentioned=mentioned,
        edited_ts=edited_ts,
    )


def _edit_event(new_text, old_text, *, ts="1790126062.118200", thread_ts=ROOT_TS, edited=True) -> dict:
    message = {"user": USER, "text": new_text, "ts": ts}
    if thread_ts:
        message["thread_ts"] = thread_ts
    if edited:
        message["edited"] = {"user": USER, "ts": "1790126090.000000"}
    previous = {"user": USER, "text": old_text, "ts": ts}
    return {
        "type": "message",
        "subtype": "message_changed",
        "channel": CHANNEL,
        "message": message,
        "previous_message": previous,
    }


def _texts(message: dict) -> str:
    parts = [message.get("text") or ""]
    for attachment in message.get("attachments") or []:
        parts.append(attachment.get("fallback") or "")
        for block in attachment.get("blocks") or []:
            if block.get("text"):
                parts.append(block["text"]["text"])
            parts.extend(field["text"] for field in block.get("fields") or [])
    return "\n".join(parts)


def test_top_level_mention_starts_its_own_thread():
    inbound = conversation.parse_message(_event(f"<@{BOT}> find me pet trackers"), BOT)

    assert inbound.text == "find me pet trackers"
    assert inbound.mentioned is True
    assert inbound.root_ts == ROOT_TS
    assert inbound.thread_id == f"slack:{CHANNEL}:{ROOT_TS}"


def test_reply_in_thread_maps_to_the_same_conversation():
    first = conversation.parse_message(_event(f"<@{BOT}> find me pet trackers"), BOT)
    reply = conversation.parse_message(
        _event("leave out Kickstarter", ts="1790126062.118200", thread_ts=ROOT_TS), BOT
    )

    assert reply.mentioned is False
    assert reply.thread_id == first.thread_id


@pytest.mark.parametrize(
    "event",
    [
        _event("edited by Slack itself", subtype="message_changed"),
        _event("said by another bot", bot_id="B123"),
        _event("said by the bot itself") | {"user": BOT},
        _event(f"<@{BOT}>"),
        _event("no channel") | {"channel": ""},
        _event("someone joined the channel", subtype="channel_join"),
    ],
    ids=["changed-without-message", "other-bot", "self", "bare-mention", "no-channel", "join"],
)
def test_messages_that_are_not_a_person_talking_are_dropped(event):
    assert conversation.parse_message(event, BOT) is None


def test_an_edit_is_read_as_an_edit_of_the_old_line():
    inbound = conversation.parse_message(_edit_event("leave out Indiegogo", "leave out Kickstarter"), BOT)

    assert inbound.text == "leave out Indiegogo"
    assert inbound.ts == "1790126062.118200"
    assert inbound.edited_ts == "1790126090.000000"
    assert inbound.thread_id == f"slack:{CHANNEL}:{ROOT_TS}"


@pytest.mark.parametrize(
    "event",
    [
        _edit_event("look at this https://x.com", "look at this https://x.com", edited=False),
        _edit_event("same words", "same words"),
        _edit_event("the bot's card", "the bot's card") | {"message": {"bot_id": "B0TESTBOT01", "user": BOT}},
    ],
    ids=["unfurl-no-edited", "same-text", "bot-card-updated"],
)
def test_changes_that_are_not_a_person_editing_are_dropped(event):
    assert conversation.parse_message(event, BOT) is None


def test_an_edit_has_its_own_dedup_key():
    original = conversation.parse_message(
        _event("leave out Kickstarter", ts="1790126062.118200", thread_ts=ROOT_TS), BOT
    )
    edit = conversation.parse_message(_edit_event("leave out Indiegogo", "leave out Kickstarter"), BOT)

    assert original.ts == edit.ts
    assert original.dedup_key != edit.dedup_key


def test_thread_broadcast_is_still_a_person_talking():
    inbound = conversation.parse_message(
        _event("run", ts="1790126099.000100", thread_ts=ROOT_TS, subtype="thread_broadcast"), BOT
    )

    assert inbound is not None
    assert inbound.root_ts == ROOT_TS


EDIT_TS = "1790126090.000000"


@pytest.mark.parametrize(
    ("edited_ts", "thread_ts", "status", "mentioned", "root_is_card", "expected"),
    [
        (EDIT_TS, ROOT_TS, conversation.WAITING, False, False, conversation.EDITED),
        (EDIT_TS, ROOT_TS, conversation.ENDED, False, False, conversation.EDITED),
        (EDIT_TS, "", conversation.NO_CONVERSATION, True, False, conversation.EDITED),
        (EDIT_TS, ROOT_TS, conversation.NO_CONVERSATION, False, False, conversation.IGNORE),
        (EDIT_TS, "", conversation.NO_CONVERSATION, False, False, conversation.IGNORE),
        ("", "", conversation.NO_CONVERSATION, False, False, conversation.IGNORE),
        ("", "", conversation.NO_CONVERSATION, True, False, conversation.START),
        ("", ROOT_TS, conversation.WAITING, False, False, conversation.RESUME),
        ("", ROOT_TS, conversation.WAITING, True, False, conversation.RESUME),
        ("", ROOT_TS, conversation.FAILED, False, False, conversation.RETRY),
        ("", ROOT_TS, conversation.ENDED, False, False, conversation.FINISHED),
        ("", ROOT_TS, conversation.NO_CONVERSATION, False, False, conversation.IGNORE),
        ("", ROOT_TS, conversation.NO_CONVERSATION, True, True, conversation.START),
        ("", ROOT_TS, conversation.NO_CONVERSATION, True, False, conversation.OTHER_THREAD),
    ],
)
def test_decide_table(edited_ts, thread_ts, status, mentioned, root_is_card, expected):
    inbound = _inbound(
        "x", ts="1790126100.000100", thread_ts=thread_ts, mentioned=mentioned, edited_ts=edited_ts
    )

    assert conversation.decide(inbound, status, root_is_card=root_is_card) == expected


def test_decide_refuses_an_unknown_status():
    with pytest.raises(ValueError, match="unknown conversation status"):
        conversation.decide(_inbound("x", thread_ts=ROOT_TS), "running", root_is_card=False)


@pytest.mark.parametrize(
    ("thread_ts", "status", "mentioned", "edited_ts", "expected"),
    [
        (ROOT_TS, conversation.NO_CONVERSATION, True, "", True),
        (ROOT_TS, conversation.NO_CONVERSATION, False, "", False),
        (ROOT_TS, conversation.WAITING, True, "", False),
        ("", conversation.NO_CONVERSATION, True, "", False),
        (ROOT_TS, conversation.NO_CONVERSATION, True, EDIT_TS, False),
    ],
)
def test_card_check_only_when_it_decides_something(thread_ts, status, mentioned, edited_ts, expected):
    inbound = _inbound("x", thread_ts=thread_ts, mentioned=mentioned, edited_ts=edited_ts)

    assert conversation.needs_card_check(inbound, status) is expected


def _card_root(**overrides) -> dict:
    root = {
        "user": BOT,
        "bot_id": "B0TESTBOT01",
        "ts": "1788403874.643329",
        "attachments": [
            {
                "color": "#e8912d",
                "blocks": [
                    {"type": "header", "block_id": "aB3x", "text": {"type": "plain_text", "text": "x"}},
                    {"type": "actions", "block_id": "lead:1281:run:27", "elements": []},
                ],
            }
        ],
    }
    return root | overrides


def test_a_lead_card_is_recognised_before_and_after_the_click():
    clicked = _card_root()
    clicked["attachments"][0]["blocks"][-1] = {
        "type": "section",
        "block_id": "lead:1281:run:27",
        "text": {"type": "mrkdwn", "text": "Noted: contact"},
    }

    assert conversation.lead_card_id(_card_root(), BOT) == 1281
    assert conversation.lead_card_id(clicked, BOT) == 1281


@pytest.mark.parametrize(
    "root",
    [
        _card_root(user=USER),
        {"user": USER, "text": "everyone look at this tracker", "ts": "1790199000.000100"},
        {
            "user": BOT,
            "ts": "1788403871.653939",
            "attachments": [{"blocks": [{"type": "section", "block_id": "eOkm/"}]}],
        },
    ],
    ids=["posted-by-a-person", "plain-thread", "summary-card"],
)
def test_other_roots_are_not_lead_cards(root):
    assert conversation.lead_card_id(root, BOT) is None


def test_a_lead_card_with_an_unreadable_id_is_not_guessed():
    root = _card_root()
    root["attachments"][0]["blocks"][-1]["block_id"] = "lead:abc:run:27"

    assert conversation.lead_card_id(root, BOT) is None


def test_initial_state_gives_every_field():
    state = initial_state("find me pet trackers")

    assert set(state) == set(InteractiveState.__annotations__)
    assert state["messages"] == ["User: find me pet trackers"]


def _plan(**overrides) -> dict:
    plan = {
        "version": 2,
        "queries": [{"text": "Kickstarter AND pet tracker", "filters": {}}],
        "assumptions": "What I understood:find pet tracker teams\nCategory terms: pet tracker",
        "estimated_cost_usd": 0.1,
        "posted_since": "2026-07-28",
        "posted_limit": None,
        "time_said": "the last two months",
        "time_understood": True,
    }
    return plan | overrides


_DEFAULT = {"posted_since": None, "posted_limit": "month", "time_said": "", "time_understood": False}


def _fields(message) -> list[str]:
    blocks = message["attachments"][0]["blocks"]
    return [field["text"] for block in blocks for field in block.get("fields", [])]


def test_the_post_window_sits_in_the_top_row_with_the_words_he_said():
    fields = _fields(query_messages.plan_message(_plan()))

    assert fields[4:] == ["*Post age*", '*posts since 2026-07-28* (you said "the last two months")']


def test_an_hour_level_window_shows_the_time_in_utc():
    plan = _plan(posted_since="2026-09-28T05:00:00Z", time_said="the last 6 hours")

    assert _fields(query_messages.plan_message(plan))[5] == (
        '*posts since 2026-09-28 05:00 UTC* (you said "the last 6 hours")'
    )


def test_the_other_three_windows_on_the_card():
    unsaid = _plan(**_DEFAULT)
    anytime = _plan(**_DEFAULT | {"posted_limit": "any", "time_said": "any time", "time_understood": True})
    unparsed = _plan(**_DEFAULT | {"time_said": "the first half of this year"})

    assert (
        _fields(query_messages.plan_message(unsaid))[5]
        == "*the last month* (month; no time range given, using the default)"
    )
    assert _fields(query_messages.plan_message(anytime))[5] == '*any time* (you said "any time")'
    assert _fields(query_messages.plan_message(unparsed))[5] == (
        '*the last month* (month; could not convert "the first half of this year", using the default)'
    )


def test_every_default_window_has_a_chinese_name():
    from models import POSTED_WITHIN_VALUES

    for value in POSTED_WITHIN_VALUES[1:]:
        assert query_messages.plan_message(_plan(**_DEFAULT | {"posted_limit": value}))["attachments"]


def test_the_window_text_for_the_conversation_log_has_no_markup():
    assert query_messages.window_text(_plan()) == 'posts since 2026-07-28 (you said "the last two months")'


def test_plan_card_copies_assumptions_verbatim():
    plan = _plan()
    message = query_messages.render_interrupt({"kind": "go", "plan": plan, "estimated_cost_usd": 0.1})

    assert "text" not in message
    attachment = message["attachments"][0]
    assert attachment["color"] == query_messages.PLAN_COLOR
    assert attachment["fallback"] == "Plan v2, 1 queries, estimated $0.10"
    text = _texts(message)
    assert "`Kickstarter AND pet tracker`" in text
    assert plan["assumptions"] in text
    assert '"run"' in text
    assert not any(block["type"] == "actions" for block in attachment["blocks"])


def test_plan_color_is_not_one_the_digest_already_uses():
    from delivery import cards

    assert query_messages.PLAN_COLOR not in {cards.SUMMARY_COLOR, *cards.BAND_COLORS.values()}


def test_plan_card_without_queries_skips_the_query_list():
    plan = _plan(queries=[], assumptions="I could not draft a single usable query", estimated_cost_usd=0.0)

    assert "Searches to run" not in _texts(query_messages.render_interrupt({"kind": "go", "plan": plan}))


def test_long_assumptions_are_split_below_the_section_limit():
    lines = [f"Dropped no. {i}: {'x' * 200}" for i in range(40)]
    plan = _plan(assumptions="\n".join(lines))
    blocks = query_messages.plan_message(plan)["attachments"][0]["blocks"]

    assert all(len(block["text"]["text"]) <= 3000 for block in blocks if "text" in block)
    joined = "\n".join(block["text"]["text"] for block in blocks if "text" in block)
    assert all(line in joined for line in lines)


def test_clarify_interrupt_is_just_the_question():
    assert query_messages.render_interrupt({"kind": "clarify", "question": "Which kind of device?"}) == {
        "text": "Which kind of device?"
    }


def test_ended_replies():
    assert query_messages.render_ended({"decision": "cancel", "messages": []}) == {
        "text": query_messages.CANCELLED_TEXT
    }
    assert query_messages.render_ended(
        {"decision": "run", "messages": ["AI: Harvest done. run 31, completed, 23 companies found"]}
    ) == {"text": "Harvest done. run 31, completed, 23 companies found"}


@pytest.fixture
def graph_env(monkeypatch):
    env = {
        "harvest_calls": [0],
        "harvest_fails": None,
        "deliver_calls": [0],
        "deliver_fails": [0],
        "contacts_calls": [0],
        "contacts_fails": [0],
        "intent_fails": [0],
        "ask_first": False,
        "await_fails": [0],
        "clarify_fails": [0],
        "opened": [0],
        "card_roots": {},
        "card_checks": [],
        "load_calls": [0],
        "ask_fails": [0],
        "plan_calls": [0],
        "judge_calls": [0],
        "await_plan_fails": [0],
        "write_calls": [0],
        "await_write_fails": [0],
        "feedback_calls": [0],
    }

    def fake_understand_intent(state):
        if env["intent_fails"][0]:
            env["intent_fails"][0] -= 1
            raise RuntimeError("OpenAI timed out (test stub)")
        unclear = env["ask_first"] and state["clarify_rounds"] == 0
        return {
            "intent_result": {
                "intent": {
                    "goal": "find pet tracker teams",
                    "topics": [] if unclear else ["pet tracker"],
                    "events": [],
                    "exclusions": [],
                    "time_said": "",
                    "max_spend_usd": 0.0,
                    "unsupported": [],
                },
                "clarification_question": "Which kind of device should the companies be building?"
                if unclear
                else "",
            }
        }

    def fake_retrieve_knowledge(state):
        return {"knowledge": {"avoid": [], "topics_searched": [], "known_queries": [], "known_lead_total": 0}}

    def fake_run_harvest(state, config):
        env["harvest_calls"][0] += 1
        if env["harvest_fails"] is not None:
            raise env["harvest_fails"]
        return {"run_id": 31, "messages": ["AI: Harvest done. run 31, completed, 23 companies found"]}

    def fake_deliver(state, config):
        env["deliver_calls"][0] += 1
        if env["deliver_fails"][0]:
            env["deliver_fails"][0] -= 1
            raise RuntimeError("Slack timed out (test stub)")
        return {
            "messages": [
                "AI: Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/p1"
            ]
        }

    def fake_find_contacts(state, config):
        env["contacts_calls"][0] += 1
        if env["contacts_fails"][0]:
            env["contacts_fails"][0] -= 1
            raise RuntimeError("contact lookup crashed (test stub)")
        return {"messages": ["AI: Contact lookup (test stub)"]}

    def fake_draft_queries(client, *, intent, knowledge, lines, feedback, previous_plan, config):
        return PlanDraft(queries=({"text": "Kickstarter AND pet tracker", "filters": {}},))

    def fake_read_decision(client, lines, plan, *, feedback, config):
        decision = {"run": "run", "never mind": "cancel"}.get(feedback.strip(), "replan")
        return ReplyJudgement(decision=decision, reason="test stub")

    def crash_after_reply(real, counter):

        def node(state):
            out = real(state)
            if env[counter][0]:
                env[counter][0] -= 1
                raise RuntimeError(f"{real.__name__} failed after receiving the reply (test stub)")
            return out

        return node

    monkeypatch.setattr(
        "triggers.interactive_discovery.query.graph.understand_intent", fake_understand_intent
    )
    monkeypatch.setattr(
        "triggers.interactive_discovery.query.graph.retrieve_knowledge", fake_retrieve_knowledge
    )
    monkeypatch.setattr("triggers.interactive_discovery.query.graph.run_harvest", fake_run_harvest)
    monkeypatch.setattr("triggers.interactive_discovery.query.graph.deliver", fake_deliver)
    monkeypatch.setattr("triggers.interactive_discovery.query.graph.find_contacts", fake_find_contacts)
    monkeypatch.setattr(
        "triggers.interactive_discovery.query.graph.await_go",
        crash_after_reply(nodes.await_go, "await_fails"),
    )
    monkeypatch.setattr(
        "triggers.interactive_discovery.query.graph.ask_clarification",
        crash_after_reply(nodes.ask_clarification, "clarify_fails"),
    )
    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.build_llm_client", lambda: None)
    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.draft_queries", fake_draft_queries)
    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.read_decision", fake_read_decision)

    def fake_drafting_retrieve(state):
        env["load_calls"][0] += 1
        return {
            "lead": {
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
                ],
                "people": [
                    {
                        "name": "Anne-Marie Dubois",
                        "relation": "member",
                        "position": "Founder & CEO",
                        "profile_url": "https://www.linkedin.com/in/jpdubois",
                    },
                ],
            },
            "knowledge": {"evidence": []},
        }

    draft_script = {
        "write them an email": {"recipient_ai_understood": 1, "form_user_requested": "email"},
        "an email, to Anne-Marie": {
            "form_user_requested": "email",
            "recipient_user_requested": "Anne-Marie",
            "recipient_ai_understood": 2,
        },
        "an email": {"recipient_ai_understood": 1, "form_user_requested": "email"},
    }

    def fake_plan_drafts(state):
        env["plan_calls"][0] += 1
        line = state["messages"][-1].removeprefix("User: ")
        blank = {
            "plan_number": 1 if state["plan"] else 0,
            "user_words": line,
            "recipient_user_requested": "",
            "recipient_ai_understood": 0,
            "email_user_requested": "",
            "email_ai_understood": "",
            "form_user_requested": "",
            "emphasis_user_requested": [],
            "form_ai_planned": "",
            "selling_points_ai_planned": ["moq"],
            "opening_ai_planned": 0,
            "reason_ai_planned": "",
        }
        if line in draft_script:
            drafts = [blank | draft_script[line]]
        else:
            drafts = [blank | {"user_words": "", "form_ai_planned": "email"}]
        result = {
            "count_user_requested": 0,
            "count_user_words": "",
            "drafts": drafts,
            "language_user_requested": "",
            "tone_user_requested": "",
            "unsupported": [],
        }
        finalized = finalize_plan(
            result, state["lead"], load_plan_config(), previous=state["plan"], drafts=state["drafts"]
        )
        return {
            "ai_plan": result,
            "plan": plan_to_state(finalized.plan),
            "drafts": drafts_after_plan(state["drafts"], finalized),
        }

    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.retrieve_knowledge", fake_drafting_retrieve
    )
    monkeypatch.setattr("triggers.interactive_discovery.drafting.graph.plan_drafts", fake_plan_drafts)

    def fake_classify_plan_reply(state):
        env["judge_calls"][0] += 1
        decision = {"go ahead": "approve", "never mind": "cancel"}.get(state["plan_feedback"], "revise")
        return {"decision": decision} if decision == "revise" else {"decision": decision, "plan_feedback": ""}

    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.classify_plan_reply", fake_classify_plan_reply
    )
    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.await_plan",
        crash_after_reply(draft_nodes.await_plan, "await_plan_fails"),
    )
    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.ask_request",
        crash_after_reply(draft_nodes.ask_request, "ask_fails"),
    )

    def fake_write_draft(state):
        env["write_calls"][0] += 1
        drafts = {k: dict(v) for k, v in state["drafts"].items()}
        written = []
        for key, entry in drafts.items():
            if entry["status"] in ("planned", "rewrite"):
                entry.update(
                    status="written", version=entry["version"] + 1, text=f"draft text {key}", feedback=""
                )
                entry["plan_version"] = next(
                    s["plan_version"] for s in state["plan"]["slots"] if s["number"] == int(key)
                )
                written.append(int(key))
        return {"drafts": drafts, "written_now": sorted(written)}

    def fake_classify_feedback(state):
        env["feedback_calls"][0] += 1
        reply = state["draft_feedback"]
        drafts = {k: dict(v) for k, v in state["drafts"].items()}
        if reply == "never mind":
            return {"decision": "cancel", "verdicts": [], "written_now": []}
        if reply == "all good":
            for entry in drafts.values():
                if entry["status"] == "written":
                    entry["status"] = "approved"
            done = {"decision": "done", "verdicts": [], "written_now": [], "plan_feedback": ""}
            return {"drafts": drafts, **done}
        return {"decision": "wait", "verdicts": [], "written_now": [], "plan_feedback": ""}

    monkeypatch.setattr("triggers.interactive_discovery.drafting.graph.write_draft", fake_write_draft)
    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.classify_feedback", fake_classify_feedback
    )
    monkeypatch.setattr("triggers.interactive_discovery.drafting.graph.record_round", lambda state: {})
    monkeypatch.setattr(
        "triggers.interactive_discovery.drafting.graph.await_write",
        crash_after_reply(draft_nodes.await_write, "await_write_fails"),
    )

    saver = InMemorySaver()

    @contextlib.contextmanager
    def opener():
        env["opened"][0] += 1
        yield saver

    def root_card(channel, root_ts):
        env["card_checks"].append((channel, root_ts))
        return env["card_roots"].get(root_ts)

    env["runner"] = runner_module.ConversationRunner(
        [slack_conversation.query_graph(), draft_conversation.drafting_graph()],
        root_card=root_card,
        saver_opener=opener,
    )
    env["app"] = build_graph(saver)
    env["draft_app"] = build_draft_graph(saver)
    return env


def _status(env, thread_id=f"slack:{CHANNEL}:{ROOT_TS}") -> str:
    return runner_module.conversation_status(env["app"].get_state({"configurable": {"thread_id": thread_id}}))


def _start(env) -> dict:
    return env["runner"].handle(_inbound("find me pet trackers", mentioned=True))


def _say(env, text, ts) -> dict:
    return env["runner"].handle(_inbound(text, ts=ts, thread_ts=ROOT_TS))


def _fallback(message: dict) -> str:
    return message["attachments"][0]["fallback"]


def test_channel_chatter_never_opens_a_connection(graph_env):
    assert graph_env["runner"].handle(_inbound("haha we really have to finish this in time")) is None
    assert graph_env["opened"] == [0]


def test_start_then_cancel_then_finished(graph_env):
    card = _start(graph_env)
    assert _fallback(card).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING

    assert _say(graph_env, "never mind", "1790126100.000100") == {"text": query_messages.CANCELLED_TEXT}
    assert _status(graph_env) == conversation.ENDED
    assert graph_env["harvest_calls"] == [0]

    assert _say(graph_env, "find another batch", "1790126200.000100") == {
        "text": query_messages.FINISHED_TEXT
    }


def test_run_reports_what_deliver_said(graph_env):
    _start(graph_env)

    assert _say(graph_env, "run", "1790126100.000100") == {
        "text": "Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/p1"
    }
    assert graph_env["harvest_calls"] == [1]
    assert graph_env["deliver_calls"] == [1]


def test_a_crashed_deliver_is_retried_without_harvesting_again(graph_env):
    _start(graph_env)
    graph_env["deliver_fails"] = [1]

    reply = _say(graph_env, "run", "1790126100.000100")
    assert reply["text"].startswith("Something went wrong")

    reply = _say(graph_env, "is it done", "1790126110.000100")
    assert reply == {
        "text": "Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/p1"
    }
    assert graph_env["harvest_calls"] == [1]
    assert graph_env["deliver_calls"] == [2]


def test_a_crashed_find_contacts_is_retried_without_harvesting_again(graph_env):
    _start(graph_env)
    graph_env["contacts_fails"] = [1]

    reply = _say(graph_env, "run", "1790126100.000100")
    assert reply["text"].startswith("Something went wrong")
    assert graph_env["deliver_calls"] == [0]

    reply = _say(graph_env, "is it done", "1790126110.000100")
    assert reply == {
        "text": "Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/p1"
    }
    assert graph_env["harvest_calls"] == [1]
    assert graph_env["contacts_calls"] == [2]
    assert graph_env["deliver_calls"] == [1]


def test_failed_harvest_goes_back_to_waiting_for_go(graph_env):
    _start(graph_env)
    graph_env["harvest_fails"] = DiscoveryBusy("another discovery run is in progress (test stub)")

    reply = _say(graph_env, "run", "1790126100.000100")

    assert reply["text"].startswith("Not run")
    assert "nothing was spent" in reply["text"]
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING
    assert graph_env["harvest_calls"] == [1]

    assert _say(graph_env, "never mind", "1790126200.000100") == {"text": query_messages.CANCELLED_TEXT}
    assert graph_env["harvest_calls"] == [1]


def test_hitting_the_monthly_cap_says_why_and_keeps_the_plan(graph_env):
    import datetime as dt

    _start(graph_env)
    graph_env["harvest_fails"] = MonthlyCapReached(
        spent_usd=9.95,
        estimate_usd=0.15,
        cap_usd=10.0,
        since=dt.datetime(2026, 9, 21, tzinfo=dt.UTC),
        resets_at=dt.datetime(2026, 10, 21, tzinfo=dt.UTC),
    )

    reply = _say(graph_env, "run", "1790126100.000100")

    assert reply["text"].startswith("Not run: This billing period (since 2026-09-21)")
    assert "cap of $10.00" in reply["text"] and "2026-10-21" in reply["text"]
    assert "Nothing was spent" in reply["text"]
    assert 'say "run" again' not in reply["text"]
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING

    assert _say(graph_env, "never mind", "1790126200.000100") == {"text": query_messages.CANCELLED_TEXT}


def test_harvest_crashing_after_apify_does_not_claim_nothing_was_spent(graph_env):
    _start(graph_env)
    graph_env["harvest_fails"] = RuntimeError("the database dropped the connection (test stub)")

    reply = _say(graph_env, "run", "1790126100.000100")

    assert reply["text"].startswith("Not run")
    assert "nothing was spent" not in reply["text"]
    assert "money may already have been spent" in reply["text"]
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING


def test_harvest_left_unfinished_goes_back_to_waiting_for_go_on_retry(graph_env):
    _start(graph_env)
    graph_env["harvest_fails"] = DiscoveryBusy("another discovery run is in progress (test stub)")
    config = {"configurable": {"thread_id": f"slack:{CHANNEL}:{ROOT_TS}"}}
    with pytest.raises(RuntimeError):
        graph_env["app"].invoke(Command(resume="run"), config)
    assert graph_env["app"].get_state(config).next == ("run_harvest",)
    assert _status(graph_env) == conversation.FAILED
    graph_env["harvest_fails"] = None

    reply = _say(graph_env, "never mind", "1790126100.000100")

    assert reply["text"].startswith("The last harvest stopped before it finished")
    assert "nothing was spent" not in reply["text"]
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING
    assert graph_env["harvest_calls"] == [1]

    assert _say(graph_env, "never mind", "1790126200.000100") == {"text": query_messages.CANCELLED_TEXT}
    assert graph_env["harvest_calls"] == [1]


def test_crash_after_reply_to_the_plan_asks_for_the_reply_again(graph_env):
    _start(graph_env)
    graph_env["await_fails"][0] = 1

    reply = _say(graph_env, "run", "1790126100.000100")

    assert reply["text"].startswith("Your last message could not be processed")
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING
    assert graph_env["harvest_calls"] == [0]

    assert _say(graph_env, "never mind", "1790126200.000100") == {"text": query_messages.CANCELLED_TEXT}
    assert graph_env["harvest_calls"] == [0]


def test_crash_after_answering_a_clarification_asks_it_again(graph_env):
    graph_env["ask_first"] = True
    assert _start(graph_env) == {"text": "Which kind of device should the companies be building?"}
    graph_env["clarify_fails"][0] = 1

    reply = _say(graph_env, "trackers", "1790126100.000100")

    assert reply["text"].startswith("Your last message could not be processed")
    assert reply["text"].endswith("Which kind of device should the companies be building?")
    assert _status(graph_env) == conversation.WAITING

    card = _say(graph_env, "pet trackers", "1790126200.000100")
    assert _fallback(card).startswith("Plan v1")

    lines = (
        graph_env["app"]
        .get_state({"configurable": {"thread_id": f"slack:{CHANNEL}:{ROOT_TS}"}})
        .values["messages"]
    )
    assert "User: trackers" not in lines
    assert lines.count("User: pet trackers") == 1
    assert lines.count("AI: Which kind of device should the companies be building?") == 1


def test_crash_after_reply_left_unrecovered_goes_back_on_retry(graph_env):
    _start(graph_env)
    graph_env["await_fails"][0] = 1
    config = {"configurable": {"thread_id": f"slack:{CHANNEL}:{ROOT_TS}"}}
    with pytest.raises(RuntimeError):
        graph_env["app"].invoke(Command(resume="run"), config)
    snapshot = graph_env["app"].get_state(config)
    assert snapshot.interrupts and snapshot.next == ()
    assert _status(graph_env) == conversation.FAILED

    reply = _say(graph_env, "never mind", "1790126100.000100")

    assert reply["text"].startswith("Your last reply hit an error before it was processed")
    assert _fallback(reply).startswith("Plan v1")
    assert _status(graph_env) == conversation.WAITING
    assert graph_env["harvest_calls"] == [0]

    assert _say(graph_env, "never mind", "1790126200.000100") == {"text": query_messages.CANCELLED_TEXT}
    assert graph_env["harvest_calls"] == [0]


def test_failed_llm_step_retries_without_taking_the_new_line(graph_env):
    graph_env["intent_fails"][0] = 1

    first = _start(graph_env)
    assert "Reply with anything" in first["text"]
    assert _status(graph_env) == conversation.FAILED

    card = _say(graph_env, "is it done", "1790126100.000100")
    assert _fallback(card).startswith("Plan v1")

    lines = (
        graph_env["app"]
        .get_state({"configurable": {"thread_id": f"slack:{CHANNEL}:{ROOT_TS}"}})
        .values["messages"]
    )
    assert "User: is it done" not in lines
    assert lines[0] == "User: find me pet trackers"


CARD_TS = "1790199000.000100"


def _draft_status(env, card_ts=CARD_TS) -> str:
    return runner_module.conversation_status(
        env["draft_app"].get_state({"configurable": {"thread_id": f"draft:{CHANNEL}:{card_ts}"}})
    )


def _draft_values(env, card_ts=CARD_TS) -> dict:
    return env["draft_app"].get_state({"configurable": {"thread_id": f"draft:{CHANNEL}:{card_ts}"}}).values


def test_mention_under_a_lead_card_opens_a_drafting_conversation(graph_env):
    graph_env["card_roots"][CARD_TS] = 1289

    reply = graph_env["runner"].handle(
        _inbound("write them an email", ts="1790200000.000300", thread_ts=CARD_TS, mentioned=True)
    )

    assert reply["text"].startswith(
        "OK, 1 for New Fern Technologies:\nDraft 1: email, sent to contact@newfern-inc.com → "
        "New Fern Technologies, the company itself"
    )
    assert graph_env["card_checks"] == [(CHANNEL, CARD_TS)]
    assert _status(graph_env, f"slack:{CHANNEL}:{CARD_TS}") == conversation.NO_CONVERSATION
    assert _draft_status(graph_env) == conversation.WAITING
    values = _draft_values(graph_env)
    assert values["lead_id"] == 1289
    assert values["messages"] == ["User: write them an email"]
    assert values["request"] == "write them an email"


def test_card_button_asks_first_and_takes_a_reply_without_mention(graph_env):
    runner = graph_env["runner"]

    first = runner.handle_card_start(CHANNEL, CARD_TS, 1289)

    assert first["text"].startswith("What outreach should I write for New Fern Technologies?")
    assert _draft_status(graph_env) == conversation.WAITING

    reply = runner.handle(_inbound("an email, to Anne-Marie", ts="1790200100.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("OK, 1 for New Fern Technologies:")
    assert "→ Anne-Marie Dubois (Founder & CEO; works at this company)" in reply["text"]
    assert graph_env["card_checks"] == []
    assert _draft_values(graph_env)["messages"] == [f"AI: {first['text']}", "User: an email, to Anne-Marie"]
    assert runner._busy == set()


def test_clicking_the_card_again_does_not_restart(graph_env):
    runner = graph_env["runner"]
    graph_env["card_roots"][CARD_TS] = 1289
    runner.handle(_inbound("write them an email", ts="1790200000.000300", thread_ts=CARD_TS, mentioned=True))
    before = _draft_values(graph_env)

    reply = runner.handle_card_start(CHANNEL, CARD_TS, 1289)

    assert reply == {"text": conversation.ALREADY_STARTED_TEXT}
    assert _draft_values(graph_env) == before
    assert graph_env["load_calls"] == [1]


def test_card_start_while_the_thread_is_busy(graph_env):
    runner = graph_env["runner"]
    slack_thread = f"slack:{CHANNEL}:{CARD_TS}"
    runner._busy.add(slack_thread)

    reply = runner.handle_card_start(CHANNEL, CARD_TS, 1289)

    assert reply == {"text": conversation.BUSY_TEXT}
    assert _draft_status(graph_env) == conversation.NO_CONVERSATION
    assert slack_thread in runner._busy


def test_a_finished_drafting_conversation_says_its_own_line(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))
    runner.handle(_inbound("go ahead", ts="1790200150.000100", thread_ts=CARD_TS))
    runner.handle(_inbound("all good", ts="1790200170.000100", thread_ts=CARD_TS))

    reply = runner.handle(_inbound("change it a bit more", ts="1790200200.000100", thread_ts=CARD_TS))

    assert reply == {"text": draft_messages.FINISHED_TEXT}


def test_a_mention_after_drafting_ended_starts_over_on_the_same_archive(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    plan = runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))["text"]
    runner.handle(_inbound("go ahead", ts="1790200150.000100", thread_ts=CARD_TS))
    runner.handle(_inbound("all good", ts="1790200170.000100", thread_ts=CARD_TS))
    assert _draft_status(graph_env) == conversation.ENDED

    reply = runner.handle(
        _inbound("an email, to Anne-Marie", ts="1790200200.000100", thread_ts=CARD_TS, mentioned=True)
    )

    assert reply["text"].startswith("OK, 1 for New Fern Technologies:")
    values = _draft_values(graph_env)
    assert values["messages"][1:] == [
        "User: an email",
        f"AI: {plan}",
        "User: go ahead",
        "AI: [drafts] draft 1 email→New Fern Technologies v1",
        "User: all good",
        "User: an email, to Anne-Marie",
    ]
    assert [s["number"] for s in values["plan"]["slots"]] == [1]
    assert values["drafts"]["1"]["status"] == "planned"
    assert values["request"] == "an email, to Anne-Marie"
    assert values["ai_plan"]["drafts"][0]["recipient_ai_understood"] == 2
    assert graph_env["plan_calls"] == [2]
    assert _draft_status(graph_env) == conversation.WAITING


def test_a_finished_query_conversation_is_not_reopened_by_a_mention(graph_env):
    _start(graph_env)
    _say(graph_env, "never mind", "1790126100.000100")

    reply = graph_env["runner"].handle(
        _inbound("<@bot> find another batch", ts="1790126200.000100", thread_ts=ROOT_TS, mentioned=True)
    )

    assert reply == {"text": query_messages.FINISHED_TEXT}


def test_crash_after_answering_the_first_question_asks_it_again(graph_env):
    runner = graph_env["runner"]
    question = runner.handle_card_start(CHANNEL, CARD_TS, 1289)["text"]
    graph_env["ask_fails"][0] = 1

    reply = runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("Your last message could not be processed")
    assert reply["text"].endswith(question)
    assert _draft_status(graph_env) == conversation.WAITING

    reply = runner.handle(_inbound("an email", ts="1790200200.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("OK, 1 for New Fern Technologies:")
    assert _draft_values(graph_env)["messages"].count("User: an email") == 1
    assert graph_env["load_calls"] == [1]
    assert graph_env["plan_calls"] == [1]


def test_card_start_errors_become_a_reply(graph_env):
    runner = graph_env["runner"]

    @contextlib.contextmanager
    def broken_opener():
        raise RuntimeError("cannot reach the database (test stub)")
        yield

    runner._saver_opener = broken_opener
    said = []

    runner._run_card_start(CHANNEL, CARD_TS, 1289, said.append)

    assert said == [{"text": "Something went wrong: RuntimeError: cannot reach the database (test stub)"}]
    assert runner._busy == set()


def test_two_graphs_cannot_share_where_they_start():
    graph = slack_conversation.query_graph()

    with pytest.raises(ValueError, match="share the same starts_in"):
        runner_module.ConversationRunner(
            [graph, dataclasses.replace(graph, thread_prefix="x")], root_card=print
        )
    with pytest.raises(ValueError, match="share the same thread_prefix"):
        runner_module.ConversationRunner([graph, dataclasses.replace(graph, starts_in="x")], root_card=print)


def test_mention_under_a_colleagues_thread_does_not_open_a_conversation(graph_env):
    other_ts = "1790199500.000100"
    reply = graph_env["runner"].handle(
        _inbound("find me trackers", ts="1790200000.000400", thread_ts=other_ts, mentioned=True)
    )

    assert reply == {"text": conversation.OTHER_THREAD_TEXT}
    assert _status(graph_env, f"slack:{CHANNEL}:{other_ts}") == conversation.NO_CONVERSATION


def test_lines_in_our_own_conversation_never_ask_slack_about_the_root(graph_env):
    _start(graph_env)
    graph_env["runner"].handle(
        _inbound(
            "look for kids GPS watches instead", ts="1790126100.000100", thread_ts=ROOT_TS, mentioned=True
        )
    )

    assert graph_env["card_checks"] == []


def test_an_edit_in_our_conversation_is_answered_and_never_enters_the_graph(graph_env):
    _start(graph_env)
    config = {"configurable": {"thread_id": f"slack:{CHANNEL}:{ROOT_TS}"}}
    before = graph_env["app"].get_state(config).values["messages"]

    reply = graph_env["runner"].handle(
        _inbound("leave out Indiegogo", ts="1790126062.118200", thread_ts=ROOT_TS, edited_ts=EDIT_TS)
    )

    assert reply == {"text": conversation.EDITED_TEXT}
    assert graph_env["app"].get_state(config).values["messages"] == before
    assert _status(graph_env) == conversation.WAITING


def test_an_edit_is_answered_even_while_the_thread_is_busy(graph_env):
    _start(graph_env)
    runner = graph_env["runner"]
    inbound = _inbound("leave out Indiegogo", ts="1790126062.118200", thread_ts=ROOT_TS, edited_ts=EDIT_TS)
    runner._busy.add(inbound.thread_id)
    said = []

    runner._run(inbound, said.append)

    assert said == [{"text": conversation.EDITED_TEXT}]
    assert inbound.thread_id in runner._busy


def test_an_edit_of_channel_chatter_never_opens_a_connection(graph_env):
    reply = graph_env["runner"].handle(_inbound("hahaha", edited_ts=EDIT_TS))

    assert reply is None
    assert graph_env["opened"] == [0]


def test_second_line_while_busy_is_not_queued(graph_env):
    _start(graph_env)
    runner = graph_env["runner"]
    inbound = _inbound("wait, add one about air monitors", ts="1790126140.000100", thread_ts=ROOT_TS)
    runner._busy.add(inbound.thread_id)
    config = {"configurable": {"thread_id": inbound.thread_id}}
    before = graph_env["app"].get_state(config).values["messages"]
    said = []

    runner._run(inbound, said.append)

    assert said == [{"text": conversation.BUSY_TEXT}]
    assert graph_env["app"].get_state(config).values["messages"] == before
    assert inbound.thread_id in runner._busy


def test_chatter_in_a_colleagues_thread_never_gets_the_busy_line(graph_env):
    runner = graph_env["runner"]
    other_ts = "1790199500.000100"
    first = _inbound("this tracker looks good", ts="1790199600.000100", thread_ts=other_ts)
    second = _inbound("yes", ts="1790199601.000100", thread_ts=other_ts)
    said = []

    runner._busy.add(first.thread_id)
    runner._run(second, said.append)
    runner._busy.discard(first.thread_id)
    runner._run(first, said.append)

    assert said == []
    assert runner._busy == set()


def test_status_is_read_again_after_occupying(graph_env, monkeypatch):
    _start(graph_env)
    _say(graph_env, "never mind", "1790126100.000100")
    runner = graph_env["runner"]
    real_route = runner._route
    calls = []

    def stale_then_real(*args, **kwargs):
        calls.append(1)
        route = real_route(*args, **kwargs)
        return dataclasses.replace(route, action=conversation.RESUME) if len(calls) == 1 else route

    monkeypatch.setattr(runner, "_route", stale_then_real)

    reply = _say(graph_env, "run", "1790126101.000100")

    assert reply == {"text": query_messages.FINISHED_TEXT}
    assert len(calls) == 2
    assert graph_env["harvest_calls"] == [0]
    assert runner._busy == set()


def test_redelivered_message_is_handled_once(graph_env):
    runner = graph_env["runner"]
    submitted = []
    runner._pool = type("FakePool", (), {"submit": lambda self, *args: submitted.append(args)})()
    inbound = _inbound("find me pet trackers", mentioned=True)

    runner.submit(inbound, print)
    runner.submit(inbound, print)

    assert len(submitted) == 1


def test_an_exception_becomes_a_reply_and_frees_the_thread(graph_env):
    runner = graph_env["runner"]

    @contextlib.contextmanager
    def broken_opener():
        raise RuntimeError("cannot reach the database (test stub)")
        yield

    runner._saver_opener = broken_opener
    inbound = _inbound("find me pet trackers", mentioned=True)
    said = []

    runner._run(inbound, said.append)

    assert said == [{"text": "Something went wrong: RuntimeError: cannot reach the database (test stub)"}]
    assert inbound.thread_id not in runner._busy


def test_the_plan_stop_approve_and_cancel(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))

    reply = runner.handle(_inbound("go ahead", ts="1790200200.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("Draft 1 · email, sent to contact@newfern-inc.com → ")
    assert "draft text 1" in reply["text"]
    assert _draft_status(graph_env) == conversation.WAITING

    reply = runner.handle(_inbound("all good", ts="1790200250.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("1 final:\nDraft 1 email → New Fern Technologies (version 1)")
    assert _draft_status(graph_env) == conversation.ENDED

    other = "1790199100.000100"
    runner.handle_card_start(CHANNEL, other, 1289)
    runner.handle(_inbound("an email", ts="1790200300.000100", thread_ts=other))

    reply = runner.handle(_inbound("never mind", ts="1790200400.000100", thread_ts=other))

    assert reply == {"text": draft_messages.CANCELLED_TEXT}
    assert _draft_status(graph_env, other) == conversation.ENDED


def test_a_revision_plans_again_and_stops_again(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))

    reply = runner.handle(_inbound("an email, to Anne-Marie", ts="1790200200.000100", thread_ts=CARD_TS))

    assert "→ Anne-Marie Dubois (Founder & CEO; works at this company)" in reply["text"]
    assert graph_env["plan_calls"] == [2]
    assert graph_env["judge_calls"] == [1]
    assert _draft_status(graph_env) == conversation.WAITING


def test_crash_after_answering_the_plan_sends_the_same_plan_again(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    plan = runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))["text"]
    graph_env["await_plan_fails"][0] = 1

    reply = runner.handle(_inbound("go ahead", ts="1790200200.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("Your last message could not be processed")
    assert reply["text"].endswith(plan)
    assert graph_env["plan_calls"] == [1]
    assert _draft_status(graph_env) == conversation.WAITING

    reply = runner.handle(_inbound("go ahead", ts="1790200300.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("Draft 1 · email")
    assert _draft_values(graph_env)["messages"].count("User: go ahead") == 1


def test_crash_after_answering_the_drafts_sends_the_same_drafts_again(graph_env):
    runner = graph_env["runner"]
    runner.handle_card_start(CHANNEL, CARD_TS, 1289)
    runner.handle(_inbound("an email", ts="1790200100.000100", thread_ts=CARD_TS))
    drafts = runner.handle(_inbound("go ahead", ts="1790200200.000100", thread_ts=CARD_TS))["text"]
    graph_env["await_write_fails"][0] = 1

    reply = runner.handle(_inbound("all good", ts="1790200300.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("Your last message could not be processed")
    assert reply["text"].endswith(drafts)
    assert graph_env["write_calls"] == [1]
    assert graph_env["feedback_calls"] == [0]

    reply = runner.handle(_inbound("all good", ts="1790200400.000100", thread_ts=CARD_TS))

    assert reply["text"].startswith("1 final:")
    assert _draft_values(graph_env)["messages"].count("User: all good") == 1
    assert graph_env["write_calls"] == [1]
