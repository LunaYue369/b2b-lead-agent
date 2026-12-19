"""The interactive discovery graph: registers nodes and edges and compiles them."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from triggers.interactive_discovery.query.intent import is_ready, load_intent_config
from triggers.interactive_discovery.query.nodes import (
    ask_clarification,
    await_go,
    classify_reply,
    deliver,
    find_contacts,
    plan_queries,
    retrieve_knowledge,
    run_harvest,
    understand_intent,
)
from triggers.interactive_discovery.query.state import InteractiveState


def route_intent(state: InteractiveState) -> str:
    """Conditional edge after understand_intent."""
    if is_ready(state["intent_result"]["intent"]):
        return "ready"

    rounds = state["clarify_rounds"]
    if rounds >= load_intent_config().max_clarify_rounds:
        print(
            f"[route] already asked {rounds} clarifying rounds; not asking again, planning with the intent "
            "as it is: "
            f"topics={state['intent_result']['intent']['topics']}"
        )
        return "give_up"

    return "clarify"


def route_by_decision(state: InteractiveState) -> str:
    """Conditional edge after classify_reply, by the decision field."""
    return state["decision"]


def build_graph(checkpointer: BaseCheckpointSaver):
    """Wire the nodes into a graph and compile it."""
    builder = StateGraph(InteractiveState)

    builder.add_node("understand_intent", understand_intent)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("retrieve_knowledge", retrieve_knowledge)
    builder.add_node("plan_queries", plan_queries)
    builder.add_node("await_go", await_go)
    builder.add_node("classify_reply", classify_reply)
    builder.add_node("run_harvest", run_harvest)
    builder.add_node("find_contacts", find_contacts)
    builder.add_node("deliver", deliver)

    builder.add_edge(START, "understand_intent")

    builder.add_edge("ask_clarification", "understand_intent")
    builder.add_edge("retrieve_knowledge", "plan_queries")
    builder.add_edge("plan_queries", "await_go")
    builder.add_edge("await_go", "classify_reply")
    builder.add_edge("run_harvest", "find_contacts")
    builder.add_edge("find_contacts", "deliver")
    builder.add_edge("deliver", END)

    builder.add_conditional_edges(
        "understand_intent",
        route_intent,
        {
            "ready": "retrieve_knowledge",
            "give_up": "retrieve_knowledge",
            "clarify": "ask_clarification",
        },
    )

    builder.add_conditional_edges(
        "classify_reply",
        route_by_decision,
        {
            "replan": "understand_intent",
            "run": "run_harvest",
            "cancel": END,
        },
    )

    return builder.compile(checkpointer=checkpointer)
