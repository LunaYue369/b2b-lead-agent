from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from triggers.interactive_discovery.drafting.feedback import (
    DECISIONS,
    FeedbackCallFailed,
    FeedbackConfig,
    FeedbackJudgement,
    SlotVerdict,
    apply_feedback,
    build_feedback_messages,
    load_feedback_config,
    parse_feedback,
    read_feedback,
)


def _slot(number: int, form: str = "email", recipient: dict | None = None) -> dict:
    return {
        "number": number,
        "plan_version": 1,
        "form": form,
        "recipient": recipient,
        "address": None,
        "emphasis": [],
        "selling_points": ["moq"],
        "opening": 0,
        "sources": [number - 1],
    }


def _entry(status: str, version: int = 1, feedback: str = "", number: int = 1) -> dict:
    return {
        "status": status,
        "version": version,
        "plan_version": 1,
        "text": f"text v{version}",
        "feedback": feedback,
        "problems": [],
        "slot": _slot(number),
    }


def _plan(drafts: dict) -> dict:
    return {"slots": [_slot(int(k)) for k in sorted(drafts, key=int) if drafts[k]["status"] != "dropped"]}


def _apply(drafts: dict, judgement: FeedbackJudgement, limit: int = 4):
    return apply_feedback(drafts, _plan(drafts), judgement, limit=limit)


def _judged(*slots: SlotVerdict, add=(), cancel=False, round_plan="", round_content="") -> FeedbackJudgement:
    return FeedbackJudgement(
        cancel=cancel,
        slots=slots,
        add=tuple(add),
        round_plan_change=round_plan,
        round_content_change=round_content,
        reason="test",
    )


FOUR_WRITTEN = {str(n): _entry("written") for n in range(1, 5)}


def test_the_five_things_in_one_reply():
    judgement = _judged(
        SlotVerdict(1, "approve", "", ""),
        SlotVerdict(2, "drop", "", ""),
        SlotVerdict(3, "change", "make it a LinkedIn message to Dana", ""),
        SlotVerdict(4, "change", "", "shorter, and leave out the crowdfunding"),
        add=("one more email to the 1-2 address",),
    )

    applied = _apply(FOUR_WRITTEN, judgement)

    assert {k: (e["status"], e["feedback"]) for k, e in applied.drafts.items()} == {
        "1": ("approved", ""),
        "2": ("dropped", ""),
        "3": ("replan", ""),
        "4": ("rewrite", "shorter, and leave out the crowdfunding"),
    }
    assert (
        applied.plan_feedback
        == "Draft 3: make it a LinkedIn message to Dana\nAdd one more: one more email to the 1-2 address"
    )
    assert applied.verdicts == [
        {"number": 1, "verdict": "approved", "feedback": ""},
        {"number": 2, "verdict": "dropped", "feedback": ""},
        {"number": 3, "verdict": "replan", "feedback": "make it a LinkedIn message to Dana"},
        {"number": 4, "verdict": "rewrite", "feedback": "shorter, and leave out the crowdfunding"},
    ]
    assert applied.decision == "replan"
    assert FOUR_WRITTEN["1"]["status"] == "written"


def test_a_slot_with_both_halves_keeps_the_content_half_for_writing():
    applied = _apply(
        FOUR_WRITTEN, _judged(SlotVerdict(3, "change", "make it a LinkedIn message", "more casual"))
    )

    assert (applied.drafts["3"]["status"], applied.drafts["3"]["feedback"]) == ("replan", "more casual")
    assert applied.plan_feedback == "Draft 3: make it a LinkedIn message"
    assert applied.verdicts == [
        {"number": 3, "verdict": "replan", "feedback": "make it a LinkedIn message; more casual"}
    ]


def test_only_content_changes_go_straight_to_writing():
    drafts = {
        "1": _entry("approved"),
        "3": _entry("written", 2),
        "4": _entry("written", 2),
        "5": _entry("written"),
    }

    applied = _apply(
        drafts,
        _judged(
            SlotVerdict(3, "approve", "", ""),
            SlotVerdict(4, "change", "", "still too long, cut it to three sentences"),
            SlotVerdict(5, "approve", "", ""),
        ),
    )

    assert applied.decision == "rewrite"
    assert applied.plan_feedback == ""
    assert [v["number"] for v in applied.verdicts] == [3, 4, 5]


def test_unmentioned_drafts_keep_waiting():
    drafts = {"3": _entry("written"), "4": _entry("written"), "5": _entry("written")}

    applied = _apply(drafts, _judged(SlotVerdict(3, "approve", "", "")))

    assert [applied.drafts[k]["status"] for k in ("3", "4", "5")] == ["approved", "written", "written"]
    assert applied.decision == "wait"


def test_all_approved_is_done():
    drafts = {"1": _entry("written", 2), "2": _entry("dropped"), "4": _entry("written", 3)}

    applied = _apply(drafts, _judged(SlotVerdict(1, "approve", "", ""), SlotVerdict(4, "approve", "", "")))

    assert applied.decision == "done"
    assert [v["verdict"] for v in applied.verdicts] == ["approved", "approved"]


def test_an_approved_draft_can_be_reopened():
    drafts = {"1": _entry("approved"), "4": _entry("written", 3)}

    applied = _apply(
        drafts, _judged(SlotVerdict(1, "change", "", "add a line that the firmware can be customised"))
    )

    assert (applied.drafts["1"]["status"], applied.drafts["1"]["feedback"]) == (
        "rewrite",
        "add a line that the firmware can be customised",
    )
    assert applied.drafts["4"]["status"] == "written"
    assert applied.decision == "rewrite"
    assert applied.verdicts == [
        {"number": 1, "verdict": "rewrite", "feedback": "add a line that the firmware can be customised"}
    ]


def test_approving_an_approved_draft_again_records_nothing():
    applied = _apply({"1": _entry("approved")}, _judged(SlotVerdict(1, "approve", "", "")))

    assert applied.verdicts == []
    assert applied.decision == "done"


def test_a_dropped_draft_comes_back_with_its_number():
    drafts = {"1": _entry("approved"), "2": _entry("dropped", number=2) | {"text": "note to Sam v1"}}
    plan = {"slots": [_slot(1)]}

    applied = apply_feedback(drafts, plan, _judged(SlotVerdict(2, "change", "", "")), limit=4)

    assert applied.drafts["2"]["status"] == "written"
    assert [s["number"] for s in applied.plan["slots"]] == [1, 2]
    assert applied.plan["slots"][1]["sources"] == []
    assert applied.written_now == [2]
    assert applied.decision == "wait"
    assert applied.verdicts == []
    assert plan["slots"] == [_slot(1)]


@pytest.mark.parametrize(
    ("verdict", "status", "row"),
    [
        (SlotVerdict(2, "approve", "", ""), "approved", ("approved", "")),
        (SlotVerdict(2, "change", "", "shorter"), "rewrite", ("rewrite", "shorter")),
        (
            SlotVerdict(2, "change", "make it a LinkedIn message", ""),
            "replan",
            ("replan", "make it a LinkedIn message"),
        ),
    ],
)
def test_a_dropped_draft_coming_back_with_what_he_said(verdict, status, row):
    drafts = {"1": _entry("approved"), "2": _entry("dropped", number=2)}

    applied = apply_feedback(drafts, {"slots": [_slot(1)]}, _judged(verdict), limit=4)

    assert applied.drafts["2"]["status"] == status
    assert (applied.verdicts[0]["verdict"], applied.verdicts[0]["feedback"]) == row
    assert [s["number"] for s in applied.plan["slots"]] == [1, 2]


def test_a_draft_dropped_before_it_was_written_comes_back_to_be_written():
    drafts = {"1": _entry("written"), "2": _entry("dropped", version=0, number=2)}

    applied = apply_feedback(
        drafts, {"slots": [_slot(1)]}, _judged(SlotVerdict(2, "change", "", "")), limit=4
    )

    assert applied.drafts["2"]["status"] == "planned"
    assert applied.decision == "rewrite"
    assert applied.verdicts == []


def test_no_room_to_bring_one_back():
    drafts = {str(n): _entry("written", number=n) for n in (1, 3, 4, 5)} | {"2": _entry("dropped", number=2)}

    full = _apply(drafts, _judged(SlotVerdict(2, "change", "", "")))
    made_room = _apply(drafts, _judged(SlotVerdict(2, "change", "", ""), SlotVerdict(5, "drop", "", "")))

    assert full.drafts["2"]["status"] == "dropped"
    assert (
        full.notice
        == "To bring draft 2 back: a round holds at most 4 drafts (final ones count), so drop one first"
    )
    assert made_room.drafts["2"]["status"] == "written"
    assert made_room.notice == ""


def test_round_content_changes_reach_every_draft_not_yet_final():
    drafts = {
        "1": _entry("approved"),
        "2": _entry("dropped"),
        "3": _entry("written"),
        "4": _entry("written"),
    }

    applied = _apply(
        drafts, _judged(SlotVerdict(4, "change", "", "shorter"), round_content="all more casual")
    )

    assert {k: (e["status"], e["feedback"]) for k, e in applied.drafts.items()} == {
        "1": ("approved", ""),
        "2": ("dropped", ""),
        "3": ("rewrite", "all more casual"),
        "4": ("rewrite", "shorter; all more casual"),
    }
    assert applied.verdicts == [
        {"number": 3, "verdict": "rewrite", "feedback": "all more casual"},
        {"number": 4, "verdict": "rewrite", "feedback": "shorter; all more casual"},
    ]


def test_round_plan_changes_go_to_the_plan():
    applied = _apply(FOUR_WRITTEN, _judged(round_plan="all in Spanish"))

    assert applied.plan_feedback == "Whole round: all in Spanish"
    assert applied.decision == "replan"


def test_cancel_records_the_waiting_drafts_and_nothing_else():
    drafts = {"1": _entry("approved"), "3": _entry("written", 2), "4": _entry("written")}

    applied = _apply(drafts, _judged(cancel=True))

    assert applied.decision == "cancel"
    assert applied.drafts == drafts
    assert applied.verdicts == [
        {"number": 3, "verdict": "cancelled", "feedback": ""},
        {"number": 4, "verdict": "cancelled", "feedback": ""},
    ]


def test_parse_refuses_numbers_not_in_the_ledger_and_repeats():
    good = {
        "cancel": False,
        "slots": [],
        "add": [],
        "round_plan_change": "",
        "round_content_change": "",
        "reason": "",
    }

    def item(number, verdict="approve"):
        return {"number": number, "verdict": verdict, "plan_change": "", "content_change": ""}

    with pytest.raises(FeedbackCallFailed, match="the ledger only has"):
        parse_feedback(good | {"slots": [item(9)]}, FOUR_WRITTEN)
    with pytest.raises(FeedbackCallFailed, match="judged twice"):
        parse_feedback(good | {"slots": [item(1), item(1, "drop")]}, FOUR_WRITTEN)
    with pytest.raises(FeedbackCallFailed, match="missing a field"):
        parse_feedback({"cancel": False}, FOUR_WRITTEN)
    parsed = parse_feedback(good | {"slots": [item(1)], "add": [" one more article ", " "]}, FOUR_WRITTEN)
    assert parsed.slots == (SlotVerdict(1, "approve", "", ""),)
    assert parsed.add == ("one more article",)


def test_the_messages_list_every_draft_without_its_text():
    plan = {
        "slots": [
            {"number": 1, "form": "email", "recipient": None},
            {
                "number": 3,
                "form": "linkedin_message",
                "recipient": {"name": "Dana Lee", "relation": "member", "position": "Founder"},
            },
        ]
    }
    sam = {"name": "Sam Park", "relation": "not_member", "position": None}
    drafts = {
        "1": _entry("approved"),
        "2": _entry("dropped") | {"slot": _slot(2, "linkedin_note", sam)},
        "3": _entry("written", 2),
    }
    lead = {"display_name": "Finch Trackers"}

    sent = build_feedback_messages(
        ["User: draft 3 is good"], feedback="draft 3 is good", drafts=drafts, plan=plan, lead=lead
    )
    payload = json.loads(sent[1]["content"])

    assert payload["drafts"] == [
        {
            "number": 1,
            "form": "email",
            "to": "Finch Trackers, the company itself (addressed to their team)",
            "status": "final",
            "version": 1,
        },
        {
            "number": 2,
            "form": "LinkedIn connection note",
            "to": "Sam Park (not from this company, only mentioned it in a post; still worth reaching)",
            "status": "dropped",
            "version": 1,
        },
        {
            "number": 3,
            "form": "LinkedIn message",
            "to": "Dana Lee (Founder; works at this company)",
            "status": "written, waiting for the user",
            "version": 2,
        },
    ]
    assert payload["waiting"] == [3]
    assert "text v" not in sent[1]["content"]


def test_read_feedback_parses_what_the_model_said():
    answer = {
        "cancel": False,
        "slots": [{"number": 2, "verdict": "drop", "plan_change": "", "content_change": ""}],
        "add": [],
        "round_plan_change": "",
        "round_content_change": "",
        "reason": "they said to drop draft 2",
    }
    message = SimpleNamespace(content=json.dumps(answer, ensure_ascii=False), refusal=None)
    response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
    config = FeedbackConfig(model="gpt-4.1", max_tokens=800, temperature=0.0, request_timeout_seconds=30.0)

    got = read_feedback(
        client,
        ["User: drop draft 2"],
        feedback="drop draft 2",
        drafts=FOUR_WRITTEN,
        plan={"slots": []},
        lead={"display_name": "Finch Trackers"},
        config=config,
    )

    assert got.slots == (SlotVerdict(2, "drop", "", ""),)


def test_the_repo_config_loads_and_decisions_are_five():
    assert load_feedback_config().model
    assert DECISIONS == ("cancel", "replan", "rewrite", "wait", "done")
