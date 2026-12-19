"""The drafting graph: registers nodes and edges and compiles them. Runs nothing itself."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from triggers.interactive_discovery.drafting.nodes import (
    ask_request,
    await_plan,
    await_write,
    classify_feedback,
    classify_plan_reply,
    plan_drafts,
    record_round,
    retrieve_knowledge,
    write_draft,
)
from triggers.interactive_discovery.drafting.state import DraftingState


def route_after_retrieve(state: DraftingState) -> str:
    """Conditional edge after retrieve_knowledge: ask what to write first, or plan right away."""
    return "given" if state["request"] else "ask"


def route_plan_reply(state: DraftingState) -> str:
    """Conditional edge after classify_plan_reply."""
    return state["decision"]


def route_feedback(state: DraftingState) -> str:
    """Conditional edge after record_round: returns the decision classify_feedback derived."""
    return state["decision"]


def build_graph(checkpointer: BaseCheckpointSaver):
    """Wire the nodes into a graph and compile it."""
    builder = StateGraph(DraftingState)

    builder.add_node("retrieve_knowledge", retrieve_knowledge)
    builder.add_node("ask_request", ask_request)
    builder.add_node("plan_drafts", plan_drafts)
    builder.add_node("await_plan", await_plan)
    builder.add_node("classify_plan_reply", classify_plan_reply)
    builder.add_node("write_draft", write_draft)
    builder.add_node("await_write", await_write)
    builder.add_node("classify_feedback", classify_feedback)
    builder.add_node("record_round", record_round)

    builder.add_edge(START, "retrieve_knowledge")
    builder.add_edge("ask_request", "plan_drafts")
    builder.add_edge("plan_drafts", "await_plan")
    builder.add_edge("await_plan", "classify_plan_reply")
    builder.add_edge("write_draft", "await_write")
    builder.add_edge("await_write", "classify_feedback")
    builder.add_edge("classify_feedback", "record_round")

    builder.add_conditional_edges(
        "retrieve_knowledge",
        route_after_retrieve,
        {
            "ask": "ask_request",
            "given": "plan_drafts",
        },
    )

    builder.add_conditional_edges(
        "classify_plan_reply",
        route_plan_reply,
        {
            "revise": "plan_drafts",
            "approve": "write_draft",
            "cancel": "record_round",
        },
    )

    builder.add_conditional_edges(
        "record_round",
        route_feedback,
        {
            "replan": "plan_drafts",
            "rewrite": "write_draft",
            "wait": "await_write",
            "done": END,
            "cancel": END,
        },
    )

    return builder.compile(checkpointer=checkpointer)
