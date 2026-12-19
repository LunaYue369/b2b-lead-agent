from __future__ import annotations

import json

import pytest

from delivery import buttons
from delivery.cards import ACTION_APPROVE, ACTION_REJECT, ACTION_SKIP
from models import FeedbackType


def _payload(action_id: str = ACTION_APPROVE, value: str | None = None, **overrides) -> dict:
    body = {
        "user": {"id": "U04ABCD"},
        "trigger_id": "9012.34.abcd",
        "container": {"channel_id": "C0TESTCHAN1", "message_ts": "1788400486.110719"},
        "actions": [
            {
                "action_id": action_id,
                "block_id": "lead:1281:run:27",
                "value": value
                if value is not None
                else json.dumps({"lead_id": 1281, "run_id": 27}, separators=(",", ":")),
            }
        ],
    }
    body.update(overrides)
    return body


def test_a_normal_click_is_read_into_all_seven_fields():
    click = buttons.parse_click(_payload())

    assert click.lead_id == 1281
    assert click.run_id == 27
    assert click.feedback is FeedbackType.APPROVE
    assert click.user_id == "U04ABCD"
    assert click.channel == "C0TESTCHAN1"
    assert click.message_ts == "1788400486.110719"
    assert click.trigger_id == "9012.34.abcd"


def test_each_button_maps_to_its_feedback_type():
    assert buttons.parse_click(_payload(ACTION_APPROVE)).feedback is FeedbackType.APPROVE
    assert buttons.parse_click(_payload(ACTION_SKIP)).feedback is FeedbackType.SKIP
    assert buttons.parse_click(_payload(ACTION_REJECT)).feedback is FeedbackType.REJECT
    assert FeedbackType.IGNORED not in buttons.FEEDBACK_BY_ACTION.values()


@pytest.mark.parametrize(
    ("value", "why"),
    [("1281", "a bare number"), ("", "empty"), ('{"run_id":27}', "no lead_id")],
)
def test_a_value_we_cannot_read_is_refused_not_guessed(value, why):
    with pytest.raises(buttons.MalformedClick, match="cannot read"):
        buttons.parse_click(_payload(value=value))


def test_an_unknown_action_id_is_refused():
    with pytest.raises(buttons.MalformedClick, match="unknown action_id"):
        buttons.parse_click(_payload("lead_snooze"))


def test_a_payload_without_actions_is_refused():
    with pytest.raises(buttons.MalformedClick, match="no actions"):
        buttons.parse_click({})


def test_the_channel_falls_back_to_the_top_level_fields():
    body = _payload()
    del body["container"]
    body["channel"] = {"id": "C999"}
    body["message"] = {"ts": "1700000000.000001"}

    click = buttons.parse_click(body)
    assert click.channel == "C999"
    assert click.message_ts == "1700000000.000001"


def test_a_payload_with_no_channel_at_all_is_refused():
    body = _payload()
    del body["container"]
    with pytest.raises(buttons.MalformedClick, match="cannot be updated"):
        buttons.parse_click(body)


def _blocks_with_buttons() -> list[dict]:
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": "━━━"}},
        {"type": "header", "text": {"type": "plain_text", "text": ":office: Tagwise Inc."}},
        {"type": "section", "text": {"type": "mrkdwn", "text": "*Band A*    *80 / 100*"}},
        {"type": "actions", "block_id": "lead:1281:run:27", "elements": [{"type": "button"}]},
    ]


def test_the_acknowledged_card_loses_the_buttons_and_keeps_everything_else():
    click = buttons.parse_click(_payload())
    out = buttons.acknowledged_blocks(_blocks_with_buttons(), click)

    assert not any(b["type"] == "actions" for b in out)
    assert len(out) == 4
    assert "Tagwise Inc." in str(out)
    last = out[-1]["text"]["text"]
    assert "Noted: contact" in last
    assert "<@U04ABCD>" in last


def test_the_receipt_keeps_the_lead_block_id():
    click = buttons.parse_click(_payload())
    out = buttons.acknowledged_blocks(_blocks_with_buttons(), click)

    assert out[-1]["type"] == "section"
    assert out[-1]["block_id"] == "lead:1281:run:27"


def test_a_reject_note_shows_up_on_the_card():
    click = buttons.parse_click(_payload(ACTION_REJECT))
    out = buttons.acknowledged_blocks(
        _blocks_with_buttons(), click, note="this one is a crowdfunding marketing agency"
    )
    text = out[-1]["text"]["text"]
    assert "Noted: do not contact" in text
    assert "> this one is a crowdfunding marketing agency" in text


def test_acknowledging_twice_does_not_add_a_second_line():
    click = buttons.parse_click(_payload())
    once = buttons.acknowledged_blocks(_blocks_with_buttons(), click)
    twice = buttons.acknowledged_blocks(once, click)
    assert twice == once


def test_the_reject_modal_carries_the_context_it_will_need_later():
    click = buttons.parse_click(_payload(ACTION_REJECT))
    view = buttons.reject_modal(click)

    assert view["callback_id"] == buttons.REJECT_MODAL_CALLBACK
    meta = json.loads(view["private_metadata"])
    assert meta == {
        "lead_id": 1281,
        "run_id": 27,
        "channel": "C0TESTCHAN1",
        "message_ts": "1788400486.110719",
    }
    assert view["blocks"][0]["optional"] is True
    assert "trigger_id" not in view["private_metadata"]


def _submission(note: str | None = "wrong category", callback_id: str | None = None) -> dict:
    return {
        "user": {"id": "U04ABCD"},
        "view": {
            "callback_id": callback_id or buttons.REJECT_MODAL_CALLBACK,
            "private_metadata": json.dumps(
                {
                    "lead_id": 1281,
                    "run_id": 27,
                    "channel": "C0TESTCHAN1",
                    "message_ts": "1788400486.110719",
                },
                separators=(",", ":"),
            ),
            "state": {"values": {buttons.REJECT_NOTE_BLOCK: {buttons.REJECT_NOTE_ACTION: {"value": note}}}},
        },
    }


def test_a_reject_submission_is_read_into_a_click_and_a_note():
    click, note = buttons.parse_reject_submission(_submission())

    assert click.lead_id == 1281 and click.run_id == 27
    assert click.feedback is FeedbackType.REJECT
    assert click.channel == "C0TESTCHAN1"
    assert click.message_ts == "1788400486.110719"
    assert note == "wrong category"


def test_an_empty_note_is_still_a_valid_reject():
    click, note = buttons.parse_reject_submission(_submission(note=None))
    assert click.feedback is FeedbackType.REJECT
    assert note == ""


def test_a_submission_from_another_modal_is_refused():
    with pytest.raises(buttons.MalformedClick, match="not the reject-reason modal"):
        buttons.parse_reject_submission(_submission(callback_id="something_else"))


def test_a_submission_without_metadata_is_refused():
    body = _submission()
    body["view"]["private_metadata"] = ""
    with pytest.raises(buttons.MalformedClick, match="private_metadata"):
        buttons.parse_reject_submission(body)
