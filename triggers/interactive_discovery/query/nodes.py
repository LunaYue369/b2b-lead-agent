"""The nodes of the lead search graph. Nodes only orchestrate; the judgement lives in the modules they
call.
"""

from __future__ import annotations

import datetime as dt

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from delivery import send
from models import QueryPool, QuerySource, QuerySpec, SourceType
from persistence import db, discovery_db, lead_db, query_db
from query_intelligence.knowledge import build_knowledge, load_avoid, pick_relevant
from triggers.contacts import find_contacts_for_run
from triggers.digest import InteractivePush, push_interactive
from triggers.harvest import (
    build_llm_client,
    harvest_once,
    load_harvest_configs,
    load_run_config,
)
from triggers.interactive_discovery.budget import check_monthly_cap, load_budget_config
from triggers.interactive_discovery.query.intent import (
    load_intent_config,
    read_intent,
    to_state_dict,
)
from triggers.interactive_discovery.query.messages import window_text
from triggers.interactive_discovery.query.planner import (
    build_assumptions,
    draft_queries,
    estimate_cost_usd,
    load_planner_config,
    screen_queries,
)
from triggers.interactive_discovery.query.reply import load_reply_config, read_decision
from triggers.interactive_discovery.query.state import InteractiveState
from triggers.interactive_discovery.query.time_window import resolve_window


def understand_intent(state: InteractiveState) -> dict:
    """Read everything said so far and extract what the user is looking for, in one model call."""
    config = load_intent_config()

    client = build_llm_client()

    result = read_intent(
        client,
        state["messages"],
        feedback=state["plan_feedback"],
        config=config,
    )

    print(
        f"[node] understand_intent read topics={list(result.intent.topics)} "
        f"events={list(result.intent.events)}"
    )

    return {"intent_result": to_state_dict(result)}


def ask_clarification(state: InteractiveState) -> dict:
    """Ask the question understand_intent prepared and wait for the answer."""
    answer = interrupt(
        {
            "kind": "clarify",
            "question": state["intent_result"]["clarification_question"],
        }
    )

    question = state["intent_result"]["clarification_question"]
    print(f"[node] ask_clarification asked {question!r}, got {answer!r}")

    return {
        "messages": [f"AI: {question}", f"User: {answer}"],
        "clarify_rounds": 1,
    }


def retrieve_knowledge(state: InteractiveState) -> dict:
    """Before drafting queries, look at what the database knows: what to avoid, what exists, whom it found."""
    avoid = load_avoid()

    topics = state["intent_result"]["intent"]["topics"]

    with db.connect() as conn, conn.cursor() as cur:
        relevant = pick_relevant(query_db.all_queries(cur), topics)

        totals = discovery_db.execution_totals(cur)

        hits = lead_db.hits_by_query(cur, [query.query_id for query, _ in relevant])

    knowledge = build_knowledge(avoid=avoid, topics=topics, relevant=relevant, totals=totals, hits=hits)

    print(
        f"[node] retrieve_knowledge for {topics}: {len(knowledge['known_queries'])} related queries, "
        f"{knowledge['known_lead_total']} known companies, {len(knowledge['avoid'])} wordings to avoid"
    )

    return {"knowledge": knowledge}


def plan_queries(state: InteractiveState) -> dict:
    """Draft a plan: which queries, the estimated cost, the assumptions made."""
    intent = state["intent_result"]["intent"]
    knowledge = state["knowledge"]
    previous_plan = state["plan"] or None

    planner_config = load_planner_config()
    run_config = load_run_config()
    max_posts = run_config.max_posts_per_query

    draft = draft_queries(
        build_llm_client(),
        intent=intent,
        knowledge=knowledge,
        lines=state["messages"],
        feedback=state["plan_feedback"],
        previous_plan=previous_plan,
        config=planner_config,
    )

    kept, dropped = screen_queries(
        draft.queries,
        exclusions=intent["exclusions"],
        max_queries=planner_config.max_queries,
    )

    window = resolve_window(
        intent["time_said"], now=dt.datetime.now(dt.UTC), default_limit=run_config.posted_within
    )

    plan = {
        "version": (previous_plan or {}).get("version", 0) + 1,
        "queries": kept,
        "assumptions": build_assumptions(intent, kept=kept, dropped=dropped),
        "estimated_cost_usd": estimate_cost_usd(
            len(kept),
            max_posts_per_query=max_posts,
            unit_price_usd=planner_config.unit_price_usd,
        ),
        "posted_since": window.since,
        "posted_limit": window.limit,
        "time_said": window.said,
        "time_understood": window.understood,
    }

    print(
        f"[node] plan_queries drafted {len(draft.queries)}, kept {len(kept)}, "
        f"dropped {len(dropped)}, quoted ${plan['estimated_cost_usd']}"
    )

    told_user = (
        f"AI: Plan v{plan['version']}, {len(plan['queries'])} queries, "
        f"estimated ${plan['estimated_cost_usd']}, post age {window_text(plan)}. {plan['assumptions']}"
    )

    return {"plan": plan, "messages": [told_user]}


def await_go(state: InteractiveState) -> dict:
    """Send the plan and the quote, then wait at an interrupt for the user's decision."""
    reply = interrupt(
        {
            "kind": "go",
            "reply_hint": "reply in one sentence",
            "plan": state["plan"],
            "estimated_cost_usd": state["plan"]["estimated_cost_usd"],
        }
    )

    print(f"[node] await_go got the reply: {reply}")

    return {"messages": [f"User: {reply}"], "plan_feedback": str(reply)}


def classify_reply(state: InteractiveState) -> dict:
    """Classify the user's reply as revise, run or cancel."""
    judgement = read_decision(
        build_llm_client(),
        state["messages"],
        state["plan"],
        feedback=state["plan_feedback"],
        config=load_reply_config(),
    )
    decision = judgement.decision

    if decision == "run" and not state["plan"]["queries"]:
        print(
            f"[node] classify_reply said run, but this version has no query; changed to replan. "
            f"Reason: {judgement.reason}"
        )
        return {"decision": "replan", "plan_feedback": ""}

    print(f"[node] classify_reply said {decision}. Reason: {judgement.reason}")

    if decision == "replan":
        return {"decision": decision}
    return {"decision": decision, "plan_feedback": ""}


_INTERACTIVE_POOL = QueryPool.CANDIDATE
_INTERACTIVE_CADENCE_DAYS = 7


def run_harvest(state: InteractiveState, config: RunnableConfig) -> dict:
    """Harvest for real: store the plan's queries, open a run and run the whole discovery pipeline."""
    thread_id = config["configurable"]["thread_id"]

    topics = state["intent_result"]["intent"]["topics"]

    posted_since = state["plan"]["posted_since"]
    posted_limit = state["plan"]["posted_limit"]

    now = dt.datetime.now(dt.UTC)

    configs = load_harvest_configs()

    budget = load_budget_config()
    unit_price_usd = load_planner_config().unit_price_usd
    estimate_usd = state["plan"]["estimated_cost_usd"]

    with db.connect() as conn, conn.cursor() as cur:
        spent = check_monthly_cap(
            cur, estimate_usd=estimate_usd, now=now, budget=budget, unit_price_usd=unit_price_usd
        )
        print(
            f"[node] run_harvest: ${spent:.2f} spent this billing period, this run quoted at "
            f"${estimate_usd:.2f}"
        )

        specs = []
        for item in state["plan"]["queries"]:
            text = item["text"]
            filters = item["filters"]
            query_id, created = query_db.upsert_query(
                cur,
                text=text,
                source=QuerySource.INTERACTIVE,
                source_type=SourceType.LINKEDIN_POST,
                pool=_INTERACTIVE_POOL,
                cadence_days=_INTERACTIVE_CADENCE_DAYS,
                topics=topics,
                filters=filters,
            )
            if created:
                query_db.set_active(cur, query_id, active=False)
            specs.append(
                QuerySpec(
                    query_id=query_id,
                    text=text,
                    source_type=SourceType.LINKEDIN_POST,
                    pool=_INTERACTIVE_POOL,
                    cadence_days=_INTERACTIVE_CADENCE_DAYS,
                    filters=filters,
                )
            )

        run_id, result = harvest_once(
            conn,
            cur,
            specs,
            run_type="interactive",
            thread_id=thread_id,
            now=now,
            configs=configs,
            posted_within=posted_limit or "",
            posted_since=posted_since,
        )

    print(f"[node] run_harvest finished run={run_id} status={result.status} companies={result.company_count}")

    told_user = f"AI: Harvest finished. Run {run_id}, {result.status}, {result.company_count} companies found"
    return {"run_id": run_id, "messages": [told_user]}


def find_contacts(state: InteractiveState, config: RunnableConfig) -> dict:
    """Look up contacts for the companies about to get a card."""
    run_id = state["run_id"]

    try:
        with db.connect() as conn:
            report = find_contacts_for_run(conn, run_id=run_id, now=dt.datetime.now(dt.UTC))
    except Exception as err:
        print(
            f"[node] find_contacts run={run_id} failed, skipping; cards are still pushed: "
            f"{type(err).__name__}: {err}"
        )
        return {
            "messages": [
                f"AI: Contact lookup failed ({type(err).__name__}); the cards have no contact details this "
                "time"
            ]
        }

    text = (
        f"Contact lookup: {report.lead_count} leads getting a card, {report.companies_fetched} company "
        "profiles, "
        f"{report.people_looked_up} people looked up ({report.people_matched} matched), "
        f"{report.emails_from_people + report.emails_from_websites} emails, spent ${report.spent_usd}"
    )
    if report.blocked_by_cap:
        text += f". Over the monthly cap, so the paid lookups were skipped: {report.blocked_by_cap}"
    if report.actor_errors:
        text += f". One step failed and was skipped: {report.actor_errors}"
    print(f"[node] find_contacts run={run_id} {text}")
    return {"messages": [f"AI: {text}"]}


def deliver(state: InteractiveState, config: RunnableConfig) -> dict:
    """Push this run's cards to the channel and report back in the thread."""
    run_id = state["run_id"]

    thread_id = config["configurable"]["thread_id"]
    prefix, _, rest = thread_id.partition(":")
    origin_channel, _, root_ts = rest.partition(":")

    client = send.build_client()
    channel = send.read_channel()

    origin = send.permalink(client, origin_channel, root_ts) if prefix == "slack" and root_ts else None

    with db.connect() as conn, conn.cursor() as cur:
        result = push_interactive(
            cur, client, channel, run_id=run_id, now=dt.datetime.now(dt.UTC), origin=origin
        )
        conn.commit()

    link = send.permalink(client, channel, result.summary_ts) if result.summary_ts else None

    print(
        f"[node] deliver run={run_id} analysed {result.analyzed} qualified {result.qualified} "
        f"posted {result.posted} already pushed {result.already_pushed}"
    )

    return {"messages": [f"AI: {_delivered_text(result, link)}"]}


_START_OVER = " Rephrase and @ me in the channel again to start a new conversation."


def _delivered_text(result: InteractivePush, link: str | None) -> str:
    if result.run_failed:
        return (
            "Every harvest in this run failed, so there are no leads. This does not mean no company "
            "qualified: no data came back. "
            "Try again later by @-ing me in the channel."
        )

    if result.harvested == 0:
        return (
            "No posts came back this time. The search strings are probably too narrow, or the author filter "
            "is too strict."
            f"{_START_OVER}"
        )

    if result.analyzed == 0:
        return (
            f"{result.harvested} posts came back, but no company reached analysis: they were either cut by "
            "the filter rules "
            "(suppliers, off-category), still in their cooldown, or already judged not a fit."
            f"{_START_OVER}"
        )

    if result.qualified == 0 and result.summary_ts is None and not result.already_pushed:
        if result.best_score is None:
            return (
                f"All {result.analyzed} companies analysed this time are already being drafted, so there is "
                "no new card to push."
            )
        return (
            f"None of the {result.analyzed} companies analysed cleared the line (best score "
            f"{result.best_score}).{_START_OVER}"
        )

    if result.already_pushed:
        return (
            f"The {result.already_pushed} cards of this run were already pushed to the channel; they were "
            "not sent again."
        )

    text = (
        f"Analysed {result.analyzed} companies, {result.qualified} cleared the line, pushed {result.posted} "
        "cards to the channel"
    )
    if result.below_line:
        text += f" ({result.below_line} of them below the line, shown in grey)"
    if link:
        text += f": {link}"
    if result.failures:
        detail = ", ".join(f"lead {lead_id}: {code}" for lead_id, code in sorted(result.failures.items()))
        text += f". Another {len(result.failures)} could not be sent ({detail})"
    return text
