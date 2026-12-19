"""The daily scheduled discovery run, meant for a systemd timer. A batch job, not an agent."""

from __future__ import annotations

import argparse
import datetime as dt
import sys

from models import DiscoveryResult, RunStatus
from persistence import db, discovery_db, query_db
from query_intelligence import stats
from query_intelligence.selector import (
    SelectionPlan,
    load_selection_config,
    select_queries,
)
from triggers.contacts import find_contacts_for_run
from triggers.digest import push_digest
from triggers.harvest import (
    DiscoveryBusy,
    RunConfig,
    harvest_once,
    load_harvest_configs,
)


def report_plan(plan: SelectionPlan) -> None:
    """Print why today's queries were chosen."""
    print("\nQueries for today")
    for outcome in plan.per_pool:
        line = (
            f"  {outcome.pool:<10} target {outcome.target}, due {outcome.available}, chosen {outcome.chosen}"
        )
        if outcome.received:
            line += f" ({outcome.received} handed over by other pools)"
        if outcome.shortfall:
            line += f", handed over {outcome.shortfall} (not enough due in this pool)"
        print(line)
    if plan.unmet_budget:
        print(f"  {plan.unmet_budget} of the budget unused: not enough queries are due, the config is fine")
    for warning in plan.warnings:
        print(f"  [warn] {warning}")
    for spec in plan.chosen:
        print(f"  -> id={spec.query_id} [{spec.pool}] cadence={spec.cadence_days}d  {spec.text}")


def report_result(result: DiscoveryResult, *, run_config: RunConfig, qualified_score: int) -> None:
    """Print the funnel and the leads of this run."""
    print(f"\nrun {result.run_id}  status {result.status}")
    for outcome in result.per_query:
        counters = outcome.counters
        print(
            f"  query {outcome.query_id} [{outcome.status}]"
            f"  harvested {counters.raw_result_count} / billed {counters.billed_item_count}"
            f"  dropped {counters.signal_dropped_count}+{counters.candidate_dropped_count}"
            f"  companies {counters.unique_company_count}"
            f" (analysed {counters.researchable_lead_count} / cooling down {counters.cooldown_skipped_count}"
            f" / excluded {counters.excluded_skipped_count})"
            f"  first seen {counters.novel_lead_count}  qualified {counters.qualified_lead_count}"
        )
        if outcome.error:
            print(f"    harvest failed: {outcome.error}")
        if counters.drop_reasons:
            reasons = "  ".join(f"{k}={v}" for k, v in sorted(counters.drop_reasons.items()))
            print(f"    drops per rule: {reasons}")

    ranked = sorted(result.scored.items(), key=lambda item: -item[1].score)
    over = [key for key, a in ranked if a.score >= qualified_score]
    border = [
        key
        for key, a in ranked
        if run_config.review_score <= a.score < qualified_score and not a.llm.off_category
    ]
    print(
        f"\n{result.company_count} companies, {len(result.scored)} scored: "
        f"qualified (>= {qualified_score}) {len(over)} · "
        f"review band ({run_config.review_score}-{qualified_score}) {len(border)} · "
        f"other {len(result.scored) - len(over) - len(border)}"
    )
    for key, assessment in ranked:
        mark = "PASS" if key in over else ("REVW" if key in border else "    ")
        print(
            f"  {assessment.score:>3}  {mark}  lead={result.lead_ids.get(key)}  {key}"
            f"  icp={assessment.llm.icp_fit} signal={assessment.llm.signal_strength}"
            f" senior={assessment.llm.seniority} moq={assessment.llm.moq_fit}"
        )

    if result.discarded:
        print(
            f"\n{len(result.discarded)} discarded (repeated bad answers, or no usable answer from the "
            "model; not shown to anyone):"
        )
        for key, quotes in result.discarded.items():
            print(f"  {key}: {quotes[:2]}")
    for warning in result.warnings:
        print(f"[warn] {warning}")


def main(argv: list[str] | None = None) -> int:
    """Run one scheduled discovery."""
    parser = argparse.ArgumentParser(
        prog="python -m triggers.scheduled_discovery", description="The daily scheduled discovery run"
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="print which queries would run today and exit; no harvest, no cost",
    )
    parser.add_argument(
        "--replay",
        metavar="FILE",
        help="replay a saved Apify dataset JSON instead of harvesting; costs nothing",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help=(
            "roll the whole run back at the end (including its runs row): a real database, no data left "
            "behind"
        ),
    )
    parser.add_argument(
        "--skip-cooldown",
        action="store_true",
        help="ignore cooldowns and analyse every company again. Costs a lot of LLM calls; for debugging",
    )
    parser.add_argument(
        "--no-slack",
        action="store_true",
        help="harvest, score and persist as usual but push nothing to Slack; for tuning the scorer",
    )
    args = parser.parse_args(argv)

    if args.replay and not args.no_persist:
        parser.error(
            "--replay must be used with --no-persist: replayed data is weeks old, and "
            "persisting it would mark those companies as already seen for good and distort the novel metric"
        )

    selection_config = load_selection_config()
    ranking_config = stats.load_ranking_config()
    configs = load_harvest_configs()

    now = dt.datetime.now(dt.UTC)
    persist = not args.no_persist

    with db.connect() as conn, conn.cursor() as cur:
        pickable = query_db.pickable_queries(cur, now=now)
        totals = discovery_db.execution_totals(cur)
        plan = select_queries(
            pickable, stats=stats.compute(totals, config=ranking_config), config=selection_config
        )
        print(f"[trigger] {now:%Y-%m-%d %H:%M} UTC  {len(pickable)} queries due")
        report_plan(plan)

        if args.plan_only:
            print("\n--plan-only, stopping here")
            return 0

        if not plan.chosen:
            print("\nNo query is due today, nothing was done")
            return 0

        try:
            run_id, result = harvest_once(
                conn,
                cur,
                plan.chosen,
                run_type="scheduled",
                thread_id=None,
                now=now,
                configs=configs,
                replay=args.replay,
                persist=persist,
                skip_cooldown=args.skip_cooldown,
            )
        except DiscoveryBusy as exc:
            print()
            print(f"[trigger] {exc}. Today's run did not happen")
            return 1

        report_result(result, run_config=configs.run, qualified_score=configs.cooldown.qualified_score)

        if not persist:
            print(
                "--no-persist: not pushing to Slack (the leads of this run were rolled back, cards would "
                "point at missing rows)"
            )
        elif args.no_slack:
            print(
                "--no-slack: nothing pushed to Slack and no contact lookup. Everything is persisted; the "
                "leads are in the leads table"
            )
        else:
            try:
                find_contacts_for_run(conn, run_id=run_id, now=now)
            except Exception as exc:
                conn.rollback()
                print(
                    "[contacts] contact lookup failed, skipping; cards are still pushed: "
                    f"{type(exc).__name__}: {exc}"
                )

            push_digest(cur, run_id=run_id, now=now)
            conn.commit()

    return 1 if result.status is RunStatus.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
