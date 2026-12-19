from __future__ import annotations

import ast
import pathlib

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from models import validate_filters
from triggers.interactive_discovery.query.graph import build_graph, route_by_decision, route_intent
from triggers.interactive_discovery.query.intent import (
    DiscoveryIntent,
    IntentResult,
    load_intent_config,
)
from triggers.interactive_discovery.query.nodes import classify_reply
from triggers.interactive_discovery.query.planner import PlanDraft
from triggers.interactive_discovery.query.reply import DECISIONS, ReplyCallFailed, ReplyJudgement, parse_reply
from triggers.interactive_discovery.query.state import InteractiveState

FIRST_LINE = "User: find me pet tracker startups"
STUB_RUN_ID = 31

STUB_KNOWLEDGE = {"avoid": [], "topics_searched": [], "known_queries": [], "known_lead_total": 0}
QUESTION = "Which kind of device should the companies be building?"


def _intent_result(topics=("pet tracker",), question=QUESTION) -> dict:
    return {
        "intent": {
            "goal": "find prospect companies",
            "topics": list(topics),
            "events": [],
            "exclusions": [],
            "time_said": "",
            "max_spend_usd": 0.0,
            "unsupported": [],
        },
        "clarification_question": question,
    }


@pytest.fixture(autouse=True)
def _stub_retrieve_knowledge(monkeypatch):

    def fake_retrieve_knowledge(state):
        print("[node] retrieve_knowledge ran (test stub)")
        return {"knowledge": STUB_KNOWLEDGE}

    monkeypatch.setattr(
        "triggers.interactive_discovery.query.graph.retrieve_knowledge", fake_retrieve_knowledge
    )


@pytest.fixture(autouse=True)
def _stub_run_harvest(monkeypatch):

    def fake_run_harvest(state, config):
        print("[node] run_harvest ran (test stub)")
        return {"run_id": STUB_RUN_ID, "messages": ["AI: Harvest done (test stub)"]}

    monkeypatch.setattr("triggers.interactive_discovery.query.graph.run_harvest", fake_run_harvest)


@pytest.fixture(autouse=True)
def _stub_find_contacts(monkeypatch):

    def fake_find_contacts(state, config):
        print("[node] find_contacts ran (test stub)")
        return {"messages": ["AI: Contact lookup (test stub)"]}

    monkeypatch.setattr("triggers.interactive_discovery.query.graph.find_contacts", fake_find_contacts)


@pytest.fixture(autouse=True)
def _stub_deliver(monkeypatch):

    def fake_deliver(state, config):
        print("[node] deliver ran (test stub)")
        return {"messages": ["AI: Pushed 1 card to the channel (test stub)"]}

    monkeypatch.setattr("triggers.interactive_discovery.query.graph.deliver", fake_deliver)


@pytest.fixture(autouse=True)
def _no_llm_client(monkeypatch):
    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.build_llm_client", lambda: None)


@pytest.fixture(autouse=True)
def plans(monkeypatch):
    box = {
        "queries": [{"text": "Kickstarter AND pet tracker", "filters": {}}],
        "seen_feedback": None,
    }

    def fake_draft_queries(client, *, intent, knowledge, lines, feedback, previous_plan, config):
        print("[node] plan_queries ran (test stub drafting)")
        box["seen_feedback"] = feedback
        return PlanDraft(queries=tuple(box["queries"]))

    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.draft_queries", fake_draft_queries)
    return box


@pytest.fixture(autouse=True)
def replies(monkeypatch):
    box = {"table": {"run": "run", "never mind": "cancel"}}

    def fake_read_decision(client, lines, plan, *, feedback, config):
        decision = box["table"].get(feedback.strip(), "replan")
        return ReplyJudgement(decision=decision, reason=f"test stub: {feedback!r} -> {decision}")

    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.read_decision", fake_read_decision)
    return box


@pytest.fixture(autouse=True)
def intents(monkeypatch):
    box = {"queue": [_intent_result()], "seen_feedback": None, "seen_last_line": None}

    def fake_read_intent(client, lines, *, feedback, config):
        queue = box["queue"]
        value = queue[0] if len(queue) == 1 else queue.pop(0)
        box["seen_feedback"] = feedback
        box["seen_last_line"] = lines[-1]
        print("[node] understand_intent ran (test stub reading)")
        return _as_intent_result(value)

    monkeypatch.setattr("triggers.interactive_discovery.query.nodes.read_intent", fake_read_intent)
    return box


def _as_intent_result(value: dict) -> IntentResult:
    intent = value["intent"]
    return IntentResult(
        intent=DiscoveryIntent(
            goal=intent["goal"],
            topics=tuple(intent["topics"]),
            events=tuple(intent["events"]),
            exclusions=tuple(intent["exclusions"]),
            time_said=intent["time_said"],
            max_spend_usd=intent["max_spend_usd"],
            unsupported=tuple(intent["unsupported"]),
        ),
        clarification_question=value["clarification_question"],
    )


def _fresh(thread_id: str):
    app = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(
        {
            "messages": [FIRST_LINE],
            "intent_result": {},
            "clarify_rounds": 0,
            "knowledge": {},
            "plan": {},
            "plan_feedback": "",
            "decision": "",
            "run_id": None,
        },
        config,
    )
    return app, config, result


def _state(reply: str) -> InteractiveState:
    return {
        "messages": [FIRST_LINE, "AI: Plan v1, …", f"User: {reply}"],
        "intent_result": _intent_result(),
        "clarify_rounds": 0,
        "plan": {},
        "plan_feedback": reply,
        "decision": "",
        "run_id": None,
    }


def test_the_graph_has_exactly_the_three_branches_and_the_loop():
    app = build_graph(InMemorySaver())
    branches = {
        (e.source, e.target, e.data)
        for e in app.get_graph().edges
        if e.conditional and e.source == "classify_reply"
    }
    assert branches == {
        ("classify_reply", "understand_intent", "replan"),
        ("classify_reply", "run_harvest", "run"),
        ("classify_reply", "__end__", "cancel"),
    }


def test_understand_intent_has_exactly_three_ways_out():
    app = build_graph(InMemorySaver())
    ends = app.builder.branches["understand_intent"]["route_intent"].ends

    assert ends == {
        "ready": "retrieve_knowledge",
        "give_up": "retrieve_knowledge",
        "clarify": "ask_clarification",
    }


def test_the_drawn_graph_hides_one_of_those_three():
    app = build_graph(InMemorySaver())
    drawn = {
        (e.target, e.data) for e in app.get_graph().edges if e.conditional and e.source == "understand_intent"
    }

    assert drawn == {("retrieve_knowledge", "give_up"), ("ask_clarification", "clarify")}


def test_knowledge_is_read_before_the_plan_is_drafted():
    app = build_graph(InMemorySaver())
    plain = {(e.source, e.target) for e in app.get_graph().edges if not e.conditional}

    assert ("retrieve_knowledge", "plan_queries") in plain
    assert ("understand_intent", "plan_queries") not in plain


def test_the_knowledge_lands_in_state():
    app, config, _ = _fresh("slack:C1:knowledge")

    snapshot = app.get_state(config).values

    assert snapshot["knowledge"] == STUB_KNOWLEDGE


def test_the_clarify_loop_goes_back_to_understand_intent():
    app = build_graph(InMemorySaver())
    plain = {(e.source, e.target) for e in app.get_graph().edges if not e.conditional}
    assert ("__start__", "understand_intent") in plain
    assert ("ask_clarification", "understand_intent") in plain


def test_the_routing_function_is_handed_only_the_state_copy():
    app = build_graph(InMemorySaver())
    spec = app.builder.branches["classify_reply"]["route_by_decision"]
    assert spec.input_schema is InteractiveState


def test_saying_run_reaches_run_harvest(capsys):
    app, config, _ = _fresh("t:run")
    capsys.readouterr()

    result = app.invoke(Command(resume="run"), config)

    assert result["decision"] == "run"
    assert "run_harvest" in capsys.readouterr().out
    assert result["run_id"] == STUB_RUN_ID
    assert app.get_state(config).next == ()


def test_saying_cancel_never_reaches_run_harvest(capsys):
    app, config, _ = _fresh("t:cancel")
    capsys.readouterr()

    result = app.invoke(Command(resume="never mind"), config)

    assert result["decision"] == "cancel"
    assert "run_harvest" not in capsys.readouterr().out
    assert result["run_id"] is None
    assert app.get_state(config).next == ()


def test_asking_for_a_change_goes_back_and_bumps_the_version(capsys):
    app, config, first = _fresh("t:replan")
    assert first["plan"]["version"] == 1
    capsys.readouterr()

    result = app.invoke(Command(resume="leave out Kickstarter"), config)

    assert result["decision"] == "replan"
    assert result["plan"]["version"] == 2
    assert "plan_queries" in capsys.readouterr().out
    assert app.get_state(config).next == ("await_go",)
    assert result["__interrupt__"][0].value["plan"]["version"] == 2


def test_the_plan_carries_the_post_window_that_will_really_be_used():
    from triggers.harvest import load_run_config

    app, config, _ = _fresh("t:window")
    plan = app.get_state(config).values["plan"]

    assert plan["posted_since"] is None
    assert plan["posted_limit"] == load_run_config().posted_within
    assert (plan["time_said"], plan["time_understood"]) == ("", False)


def test_plan_queries_does_not_run_again_when_the_graph_resumes(capsys):
    app, config, _ = _fresh("t:noreplay")
    capsys.readouterr()

    app.invoke(Command(resume="run"), config)

    assert "plan_queries" not in capsys.readouterr().out


def test_a_reply_the_model_judged_as_run_reaches_run_harvest(replies):
    replies["table"] = {"that will do": "run"}
    app, config, _ = _fresh("t:model-run")

    result = app.invoke(Command(resume="that will do"), config)

    assert result["decision"] == "run"
    assert result["run_id"] == STUB_RUN_ID


def test_an_unrecognised_reply_falls_back_to_the_free_path(replies):
    for reply in ("leave out Kickstarter, the rest is OK", "is $0.15 per query or in total", ""):
        assert classify_reply(_state(reply))["decision"] == "replan"


def test_a_plan_with_no_usable_query_cannot_be_run(replies, capsys):
    replies["table"] = {"run": "run"}
    state = _state("run") | {"plan": {"version": 1, "queries": []}}

    assert classify_reply(state)["decision"] == "replan"
    assert "this version has no query" in capsys.readouterr().out

    ok = _state("run") | {"plan": {"version": 1, "queries": [{"text": "a", "filters": {}}]}}
    assert classify_reply(ok)["decision"] == "run"


def test_the_decision_values_and_the_branch_table_are_one_set():
    app = build_graph(InMemorySaver())
    ends = app.builder.branches["classify_reply"]["route_by_decision"].ends

    assert set(DECISIONS) == set(ends)


def test_the_model_cannot_invent_a_fourth_decision():
    with pytest.raises(ReplyCallFailed, match="only .* are valid"):
        parse_reply({"decision": "RUN", "reason": "wrong case"})


def test_the_routing_function_just_reads_the_field():
    assert route_by_decision(_state("run") | {"decision": "run"}) == "run"


def _routing_state(topics, rounds) -> InteractiveState:
    return {
        "messages": [FIRST_LINE],
        "intent_result": _intent_result(topics=topics),
        "clarify_rounds": rounds,
        "plan": {},
        "decision": "",
        "run_id": None,
    }


def test_route_intent_reads_exactly_two_things():
    cap = load_intent_config().max_clarify_rounds

    assert route_intent(_routing_state(("pet tracker",), 0)) == "ready"
    assert route_intent(_routing_state((), cap - 1)) == "clarify"
    assert route_intent(_routing_state((), cap)) == "give_up"


def test_every_key_route_intent_can_return_has_a_branch():
    app = build_graph(InMemorySaver())
    ends = app.builder.branches["understand_intent"]["route_intent"].ends
    cap = load_intent_config().max_clarify_rounds

    produced = {
        route_intent(_routing_state(topics, rounds))
        for topics, rounds in [(("pet tracker",), 0), ((), 0), ((), cap)]
    }
    assert produced == set(ends)


def test_the_routing_function_is_handed_only_the_state_copy_2a():
    app = build_graph(InMemorySaver())
    spec = app.builder.branches["understand_intent"]["route_intent"]
    assert spec.input_schema is InteractiveState


def test_missing_information_stops_at_a_question(intents):
    intents["queue"] = [_intent_result(topics=()), _intent_result(topics=("pet tracker",))]

    app, config, first = _fresh("t:clarify")

    assert app.get_state(config).next == ("ask_clarification",)
    assert first["__interrupt__"][0].value == {"kind": "clarify", "question": QUESTION}
    assert first["plan"] == {}
    assert first["clarify_rounds"] == 0
    assert first["messages"] == [FIRST_LINE]


def test_the_answer_and_the_question_both_land_in_messages(intents, capsys):
    intents["queue"] = [_intent_result(topics=()), _intent_result(topics=("pet tracker",))]
    app, config, _ = _fresh("t:answer")
    capsys.readouterr()

    result = app.invoke(Command(resume="pet trackers"), config)

    assert result["messages"][:3] == [FIRST_LINE, f"AI: {QUESTION}", "User: pet trackers"]
    assert result["messages"][3].startswith("AI: Plan v1")
    assert capsys.readouterr().out.count("understand_intent ran") == 1
    assert app.get_state(config).next == ("await_go",)
    assert result["plan"]["version"] == 1


def test_a_resumed_question_counts_as_one_round_not_two(intents):
    intents["queue"] = [_intent_result(topics=())]
    app, config, _ = _fresh("t:rounds")

    first = app.invoke(Command(resume="not sure"), config)
    assert first["clarify_rounds"] == 1

    second = app.invoke(Command(resume="still not sure"), config)
    assert second["clarify_rounds"] == 2


def test_the_clarify_loop_gives_up_instead_of_looping_forever(intents, capsys):
    intents["queue"] = [_intent_result(topics=())]
    cap = load_intent_config().max_clarify_rounds

    app, config, _ = _fresh("t:giveup")
    for i in range(cap):
        assert app.get_state(config).next == ("ask_clarification",)
        result = app.invoke(Command(resume=f"still unclear, attempt {i + 1}"), config)

    assert result["clarify_rounds"] == cap
    assert app.get_state(config).next == ("await_go",)
    assert result["plan"]["version"] == 1
    assert result["messages"].count(f"AI: {QUESTION}") == cap
    assert "not asking again" in capsys.readouterr().out


def test_both_interrupts_say_which_kind_they_are(intents):
    intents["queue"] = [_intent_result(topics=()), _intent_result(topics=("pet tracker",))]
    app, config, first = _fresh("t:kinds")

    assert first["__interrupt__"][0].value["kind"] == "clarify"

    second = app.invoke(Command(resume="pet trackers"), config)
    payload = second["__interrupt__"][0].value
    assert payload["kind"] == "go"
    assert payload["estimated_cost_usd"] == payload["plan"]["estimated_cost_usd"]


def test_every_planned_query_carries_its_own_filters():
    app = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "shape"}}

    app.invoke(
        {
            "messages": ["User: find me air-quality monitor startups"],
            "intent_result": {},
            "clarify_rounds": 0,
            "knowledge": {},
            "plan": {},
            "plan_feedback": "",
            "decision": "",
            "run_id": None,
        },
        config,
    )

    queries = app.get_state(config).values["plan"]["queries"]

    assert queries, "the plan has no query at all"
    for item in queries:
        assert set(item) == {"text", "filters"}, item
        assert isinstance(item["text"], str) and item["text"].strip()
        validate_filters(item["filters"])


def test_the_reply_to_a_plan_is_kept_in_its_own_field(plans):
    app, config, _ = _fresh("t:feedback")

    app.invoke(Command(resume="leave out Kickstarter"), config)

    values = app.get_state(config).values
    assert values["plan_feedback"] == "leave out Kickstarter"
    assert values["messages"][-2] == "User: leave out Kickstarter"
    assert plans["seen_feedback"] == "leave out Kickstarter"


def test_deciding_to_run_or_cancel_clears_the_feedback(replies):
    replies["table"] = {"run": "run"}
    app, config, _ = _fresh("t:clear")

    app.invoke(Command(resume="run"), config)

    assert app.get_state(config).values["plan_feedback"] == ""


def test_the_feedback_is_empty_before_any_plan_was_shown():
    app, config, _ = _fresh("t:first")

    assert app.get_state(config).values["plan_feedback"] == ""


def test_the_last_line_alone_cannot_tell_these_three_apart(intents):
    intents["queue"] = [_intent_result(topics=()), _intent_result(topics=("pet tracker",))]

    app, config, _ = _fresh("t:three")
    assert app.get_state(config).values["messages"][-1].startswith("User: ")
    assert app.get_state(config).values["plan_feedback"] == ""

    app.invoke(Command(resume="pet trackers"), config)
    values = app.get_state(config).values
    assert values["messages"][-2] == "User: pet trackers"
    assert values["plan_feedback"] == ""

    app.invoke(Command(resume="drop the second one"), config)
    values = app.get_state(config).values
    assert values["messages"][-2] == "User: drop the second one"
    assert values["plan_feedback"] == "drop the second one"


def test_the_two_copies_of_that_sentence_do_not_drift():
    app, config, _ = _fresh("t:drift")

    app.invoke(Command(resume="leave out Kickstarter"), config)

    values = app.get_state(config).values
    assert values["messages"][-2] == "User: " + values["plan_feedback"]


def test_understand_intent_is_handed_the_field_not_the_last_line(intents):
    intents["queue"] = [_intent_result(topics=("pet tracker",))]

    app, config, _ = _fresh("t:hands-first")
    assert intents["seen_last_line"] == FIRST_LINE
    assert intents["seen_feedback"] == ""

    app.invoke(Command(resume="leave out Kickstarter"), config)
    assert intents["seen_last_line"] == "User: leave out Kickstarter"
    assert intents["seen_feedback"] == "leave out Kickstarter"


def test_a_run_that_gets_forced_back_does_not_become_a_change_request(replies):
    replies["table"] = {"run": "run"}
    empty = _state("run") | {"plan": {"version": 1, "queries": []}}

    assert classify_reply(empty) == {"decision": "replan", "plan_feedback": ""}

    replies["table"] = {}
    assert classify_reply(_state("no crowdfunding ones")) == {"decision": "replan"}


def test_every_invoke_hands_the_graph_a_complete_state():
    roots = (pathlib.Path("scripts"), pathlib.Path("tests"))
    declared = set(InteractiveState.__annotations__)
    missing = []

    for root in roots:
        for path in sorted(root.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "invoke"
                    and node.args
                    and isinstance(node.args[0], ast.Dict)
                ):
                    continue
                keys = {k.value for k in node.args[0].keys if isinstance(k, ast.Constant)}
                if "messages" not in keys:
                    continue
                gap = declared - keys
                if gap:
                    missing.append(f"{path.as_posix()}:{node.lineno} lacks {sorted(gap)}")

    assert not missing, "these invoke calls pass an incomplete state: " + "; ".join(missing)


def test_that_check_would_have_caught_something():
    found = 0
    for root in (pathlib.Path("scripts"), pathlib.Path("tests")):
        for path in sorted(root.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "invoke"
                    and node.args
                    and isinstance(node.args[0], ast.Dict)
                    and any(isinstance(k, ast.Constant) and k.value == "messages" for k in node.args[0].keys)
                ):
                    found += 1

    assert found >= 3, (
        f"only {found} invoke calls found, fewer than expected: either the code moved or the scan is broken"
    )


def test_after_harvest_it_finds_contacts_then_delivers(capsys):
    app, config, _ = _fresh("t:run-order")
    capsys.readouterr()

    app.invoke(Command(resume="run"), config)

    out = capsys.readouterr().out
    names = ("run_harvest", "find_contacts", "deliver")
    order = [out.index(f"[node] {name} ran (test stub)") for name in names]
    assert order == sorted(order)
