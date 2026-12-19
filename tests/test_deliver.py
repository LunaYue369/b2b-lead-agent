from __future__ import annotations

import contextlib

import pytest

from delivery import send
from persistence import db
from triggers.digest import InteractivePush
from triggers.interactive_discovery.query import nodes
from triggers.interactive_discovery.query.nodes import _delivered_text


def test_a_normal_push_says_how_many_and_where():
    result = InteractivePush(
        harvested=40, analyzed=12, qualified=3, best_score=81, posted=3, summary_ts="1.0"
    )
    assert (
        _delivered_text(result, "https://x/p1")
        == "Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/p1"
    )


def test_cards_under_the_line_are_called_out_as_grey():
    result = InteractivePush(
        harvested=40, analyzed=12, qualified=0, best_score=45, posted=12, below_line=12, summary_ts="1.0"
    )
    assert _delivered_text(result, "https://x/p1") == (
        "Analysed 12 companies, 0 cleared the line, pushed 12 cards to the channel (12 of them below the "
        "line, shown in grey): https://x/p1"
    )


def test_a_failed_card_is_named_with_its_error_code():
    result = InteractivePush(
        harvested=40,
        analyzed=12,
        qualified=3,
        best_score=81,
        posted=2,
        failures={1290: "msg_too_long"},
        summary_ts="1.0",
    )
    assert _delivered_text(result, None) == (
        "Analysed 12 companies, 3 cleared the line, pushed 2 cards to the channel. Another 1 could not be "
        "sent (lead 1290: msg_too_long)"
    )


def test_nothing_over_the_line_names_the_best_score_and_says_start_over():
    result = InteractivePush(harvested=40, analyzed=12, qualified=0, best_score=45, posted=0)
    text = _delivered_text(result, None)
    assert text.startswith("None of the 12 companies analysed cleared the line (best score 45).")
    assert "@ me in the channel again" in text


def test_nothing_analyzed_is_told_apart_from_nothing_over_the_line():
    result = InteractivePush(harvested=40, analyzed=0, qualified=0, best_score=None, posted=0)
    text = _delivered_text(result, None)
    assert text.startswith("40 posts came back, but no company reached analysis")
    assert "cleared the line" not in text


def test_nothing_harvested_points_at_the_query_not_at_cooldown():
    result = InteractivePush(harvested=0, analyzed=0, qualified=0, best_score=None, posted=0)
    text = _delivered_text(result, None)
    assert text.startswith("No posts came back this time")
    assert "cooldown" not in text


def test_everything_already_in_draft_does_not_claim_a_score():
    result = InteractivePush(harvested=40, analyzed=2, qualified=0, best_score=None, posted=0)
    assert (
        _delivered_text(result, None)
        == "All 2 companies analysed this time are already being drafted, so there is no new card to push."
    )


def test_a_retry_after_a_crash_says_nothing_new_was_sent():
    result = InteractivePush(
        harvested=40, analyzed=12, qualified=3, best_score=81, posted=0, already_pushed=3
    )
    assert (
        _delivered_text(result, None)
        == "The 3 cards of this run were already pushed to the channel; they were not sent again."
    )


def test_a_failed_harvest_is_not_told_as_nothing_found():
    result = InteractivePush(harvested=0, analyzed=0, qualified=0, best_score=None, posted=0, run_failed=True)
    text = _delivered_text(result, None)
    assert text.startswith("Every harvest in this run failed")
    assert "does not mean no company qualified" in text


@pytest.fixture
def deliver_env(monkeypatch):
    env = {
        "calls": [],
        "result": InteractivePush(
            harvested=40, analyzed=12, qualified=3, best_score=81, posted=3, summary_ts="1790126080.000200"
        ),
    }

    class FakeConn:
        def commit(self):
            env["calls"].append("commit")

        def cursor(self):
            return contextlib.nullcontext("cur")

    @contextlib.contextmanager
    def fake_connect(*args, **kwargs):
        yield FakeConn()

    def fake_permalink(client, channel, ts):
        env["calls"].append(f"permalink {channel}/{ts}")
        return "https://x/root" if ts == "1790126072.000100" else "https://x/summary"

    def fake_push(cur, client, channel, *, run_id, now, origin):
        env["calls"].append(f"push run={run_id} channel={channel} origin={origin}")
        return env["result"]

    monkeypatch.setattr(db, "connect", fake_connect)
    monkeypatch.setattr(send, "build_client", lambda: "client")
    monkeypatch.setattr(send, "read_channel", lambda: "C0LEADS")
    monkeypatch.setattr(send, "permalink", fake_permalink)
    monkeypatch.setattr(nodes, "push_interactive", fake_push)
    return env


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_deliver_commits_before_it_asks_slack_for_the_summary_link(deliver_env):
    out = nodes.deliver({"run_id": 31}, _config("slack:C0TESTCHAN1:1790126072.000100"))

    assert deliver_env["calls"] == [
        "permalink C0TESTCHAN1/1790126072.000100",
        "push run=31 channel=C0LEADS origin=https://x/root",
        "commit",
        "permalink C0LEADS/1790126080.000200",
    ]
    assert out == {
        "messages": [
            "AI: Analysed 12 companies, 3 cleared the line, pushed 3 cards to the channel: https://x/summary"
        ]
    }


def test_deliver_does_not_ask_for_a_link_when_nothing_went_to_the_channel(deliver_env):
    deliver_env["result"] = InteractivePush(harvested=40, analyzed=12, qualified=0, best_score=45, posted=0)

    out = nodes.deliver({"run_id": 31}, _config("slack:C0TESTCHAN1:1790126072.000100"))

    assert [c for c in deliver_env["calls"] if c.startswith("permalink C0LEADS")] == []
    assert out["messages"][0].startswith("AI: None of the 12 companies analysed cleared the line")


def test_a_thread_id_that_is_not_from_slack_gets_no_origin_link(deliver_env):
    nodes.deliver({"run_id": 31}, _config("demo-1"))

    assert deliver_env["calls"][0] == "push run=31 channel=C0LEADS origin=None"
