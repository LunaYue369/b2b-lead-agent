"""Walks the interactive discovery graph by hand with stubbed models: no database, no cost."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from triggers.interactive_discovery.query import graph as graph_module
from triggers.interactive_discovery.query import nodes as nodes_module
from triggers.interactive_discovery.query.graph import build_graph
from triggers.interactive_discovery.query.planner import PlanDraft
from triggers.interactive_discovery.query.reply import ReplyJudgement

_SCRIPT: list[dict] = []


def _intent_result(topics: list[str], question: str) -> dict:
    return {
        "intent": {
            "goal": "find prospect companies",
            "topics": topics,
            "events": [],
            "exclusions": [],
            "time_said": "",
            "max_spend_usd": 0.0,
            "unsupported": [],
        },
        "clarification_question": question,
    }


def _stub_understand_intent(state) -> dict:
    value = _SCRIPT[0] if len(_SCRIPT) == 1 else _SCRIPT.pop(0)
    print(f"[node] understand_intent ran (stub in this script), read topics={value['intent']['topics']}")
    return {"intent_result": value}


def _stub_retrieve_knowledge(state) -> dict:
    print("[node] retrieve_knowledge ran (stub in this script, no database query)")
    return {
        "knowledge": {
            "avoid": [],
            "topics_searched": list(state["intent_result"]["intent"]["topics"]),
            "known_queries": [],
            "known_lead_total": 0,
        }
    }


def _stub_draft_queries(client, *, intent, knowledge, lines, feedback, previous_plan, config) -> PlanDraft:
    if previous_plan:
        print(f"[stub] draft_queries saw the previous plan and changed it for {feedback!r} (no model call)")
        return PlanDraft(queries=({"text": "pet tracker AND (launch OR preorder)", "filters": {}},))
    print("[stub] draft_queries, first draft (no model call)")
    return PlanDraft(
        queries=(
            {"text": "Kickstarter AND pet tracker", "filters": {"authorKeywords": "Founder OR CTO"}},
            {"text": "pet tracker NOT supplier", "filters": {}},
        ),
    )


def _stub_read_decision(client, lines, plan, *, feedback, config) -> ReplyJudgement:
    table = {"run": "run", "never mind": "cancel"}
    decision = table.get(feedback.strip(), "replan")
    print(f"[stub] read_decision classified {feedback!r} as {decision} (no model call)")
    return ReplyJudgement(
        decision=decision, reason=f"stub: {feedback!r} mapped to {decision} by a small table"
    )


def _stub_run_harvest(state, config) -> dict:
    print("[node] run_harvest ran (stub in this script, nothing harvested)")
    return {"run_id": 31, "messages": ["AI: Harvest done (stub)"]}


def _stub_find_contacts(state, config) -> dict:
    print("[node] find_contacts ran (stub in this script, no lookup)")
    return {"messages": ["AI: Contact lookup (stub)"]}


def _stub_deliver(state, config) -> dict:
    print("[node] deliver ran (stub in this script, no card pushed)")
    return {"messages": ["AI: Pushed 0 cards to the channel (stub)"]}


def _show(app, config, result, title: str) -> None:
    print()
    print(f"--- {title} ---")
    for item in result.get("__interrupt__", ()):
        print("    handed over:", item.value)
    print("    intent   =", result["intent_result"].get("intent", {}))
    print("    clarification rounds =", result["clarify_rounds"])
    print("    plan     =", result["plan"])
    print("    decision =", repr(result.get("decision", "")))
    print("    stopped at:", app.get_state(config).next, "(an empty tuple means finished)")


def main() -> None:
    """Run the walkthrough."""
    graph_module.understand_intent = _stub_understand_intent
    graph_module.retrieve_knowledge = _stub_retrieve_knowledge
    graph_module.run_harvest = _stub_run_harvest
    graph_module.find_contacts = _stub_find_contacts
    graph_module.deliver = _stub_deliver
    nodes_module.build_llm_client = lambda: None
    nodes_module.draft_queries = _stub_draft_queries
    nodes_module.read_decision = _stub_read_decision
    app = build_graph(InMemorySaver())

    print("=" * 70)
    print("Conversation 1: unclear request -> one question -> clear -> stops for approval -> change -> run")
    print("=" * 70)

    _SCRIPT[:] = [
        _intent_result([], "Which kind of device should the companies be building?"),
        _intent_result(["pet tracker"], "Should Bluetooth-only finder tags count as well?"),
    ]

    config = {"configurable": {"thread_id": "demo:1"}}

    result = app.invoke(
        {
            "messages": ["User: find me some companies"],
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
    _show(app, config, result, "first invoke: stopped at the interrupt in ask_clarification")

    result = app.invoke(Command(resume="pet trackers, ideally right after a crowdfunding campaign"), config)
    _show(
        app,
        config,
        result,
        "after the answer: question and answer are in messages, the plan is drafted, stopped at await_go",
    )

    result = app.invoke(Command(resume="leave out Kickstarter"), config)
    _show(app, config, result, "reply 'leave out Kickstarter': back to understand_intent, version becomes 2")

    result = app.invoke(Command(resume="run"), config)
    _show(app, config, result, "reply 'run': through run_harvest and deliver to END")

    print()
    print("Every line of this conversation:")
    for line in result["messages"]:
        print("   ", line)

    print()
    print("=" * 70)
    print(
        "Conversation 2: clear in one sentence -> stops for approval -> cancel; run_harvest must not be "
        "reached"
    )
    print("=" * 70)

    _SCRIPT[:] = [_intent_result(["air quality monitor"], "Only companies in North America?")]

    config2 = {"configurable": {"thread_id": "demo:2"}}
    result = app.invoke(
        {
            "messages": ["User: what is new around indoor air-quality monitors"],
            "intent_result": {},
            "clarify_rounds": 0,
            "knowledge": {},
            "plan": {},
            "plan_feedback": "",
            "decision": "",
            "run_id": None,
        },
        config2,
    )
    _show(app, config2, result, "first invoke: no question asked, stopped at await_go")

    result = app.invoke(Command(resume="never mind"), config2)
    _show(app, config2, result, "reply 'never mind': straight to END")


if __name__ == "__main__":
    main()
