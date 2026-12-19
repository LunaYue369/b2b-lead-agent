from __future__ import annotations

import random

import pytest

from delivery.cards import CardConfig, choose
from delivery.send import PushResult, permalink, post_digest
from models import NO_CONTACTS, CardEvidence, CardQuote, LeadCard

WEIGHTS = {
    "icp_fit": 25,
    "signal_strength": 20,
    "seniority": 10,
    "moq_fit": 15,
    "recency": 10,
    "reachability": 10,
    "corroboration": 10,
}

CONFIG = CardConfig(
    a_score=75,
    qualified_score=60,
    review_score=40,
    a_quota=5,
    b_quota=10,
    review_sample_size=5,
    push_below_line=False,
    weights=WEIGHTS,
)


def _card(score: int, lead_id: int) -> LeadCard:
    return LeadCard(
        lead_id=lead_id,
        display_name=f"Company {lead_id}",
        score=score,
        icp_fit=8,
        signal_strength=8,
        seniority=8,
        moq_fit=8,
        recency=6,
        reachability=2,
        corroboration=3,
        analysis="Category: makes trackers.\nVerdict: worth contacting.",
        evidence=(
            CardEvidence(
                "Menon",
                "Founder",
                "2026-08-19",
                "https://x",
                (CardQuote("We just wrapped our Kickstarter", "Said by the founder in person."),),
            ),
        ),
        unplaced_quotes=(),
        unpaired_means="",
        contacts=NO_CONTACTS,
    )


class _FakeResponse(dict):
    def __init__(self, error: str, retry_after: str | None = None) -> None:
        super().__init__(error=error)
        self.headers = {"Retry-After": retry_after} if retry_after else {}


class _FakeClient:
    def __init__(self, scripted: list) -> None:
        self._scripted = list(scripted)
        self.sent: list[dict] = []

    def chat_postMessage(self, **kwargs):  # noqa: N802 - Slack SDK method name
        self.sent.append(kwargs)
        outcome = self._scripted.pop(0) if self._scripted else f"ts-{len(self.sent)}"
        if isinstance(outcome, Exception):
            raise outcome
        return {"ts": outcome}


def _error(code: str, retry_after: str | None = None):
    from slack_sdk.errors import SlackApiError

    return SlackApiError(code, _FakeResponse(code, retry_after))


def test_the_summary_goes_first_then_one_message_per_lead():
    cards = [_card(80, 1), _card(70, 2), _card(65, 3)]
    digest = choose(cards, config=CONFIG, rng=random.Random(0))
    client = _FakeClient(["ts-summary", "ts-1", "ts-2", "ts-3"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
    )

    assert len(client.sent) == 4
    summary_blocks = client.sent[0]["attachments"][0]["blocks"]
    assert "Lead report" in summary_blocks[0]["text"]["text"]
    assert not any(b["type"] == "actions" for b in summary_blocks)
    assert result.summary_ts == "ts-summary"
    assert result.posted == {1: "ts-1", 2: "ts-2", 3: "ts-3"}
    assert result.pushed_lead_ids == [1, 2, 3]
    assert result.failures == {}
    assert all(c["channel"] == "C123" for c in client.sent)


def test_one_bad_card_does_not_stop_the_others():
    digest = choose([_card(80, 1), _card(70, 2), _card(65, 3)], config=CONFIG)
    client = _FakeClient(["ts-summary", "ts-1", _error("msg_too_long"), "ts-3"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
    )

    assert result.posted == {1: "ts-1", 3: "ts-3"}
    assert result.failures == {2: "msg_too_long"}
    assert result.pushed_lead_ids == [1, 3]
    assert len(client.sent) == 4


def test_a_failed_summary_is_raised_not_swallowed():
    from slack_sdk.errors import SlackApiError

    digest = choose([_card(80, 1)], config=CONFIG)
    client = _FakeClient([_error("not_in_channel")])

    with pytest.raises(SlackApiError):
        post_digest(
            client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
        )

    assert len(client.sent) == 1


def test_a_run_with_nothing_over_the_line_still_posts_the_summary():
    digest = choose([_card(30, 1), _card(45, 2)], config=CONFIG)
    client = _FakeClient(["ts-summary"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=15, weights=WEIGHTS, origin=None, pause=0
    )

    assert len(client.sent) == 1
    assert result.summary_ts == "ts-summary"
    assert result.posted == {}
    text = str(client.sent[0]["attachments"][0]["blocks"])
    assert "No lead in this run cleared the line" in text


def test_rate_limiting_is_retried_once_with_the_wait_slack_asks_for(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("delivery.send.time.sleep", slept.append)

    digest = choose([_card(80, 1)], config=CONFIG)
    client = _FakeClient(["ts-summary", _error("ratelimited", retry_after="3"), "ts-1"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
    )

    assert result.posted == {1: "ts-1"}
    assert slept == [3.0]
    assert len(client.sent) == 3


def test_a_non_rate_limit_error_is_not_retried():
    digest = choose([_card(80, 1)], config=CONFIG)
    client = _FakeClient(["ts-summary", _error("invalid_blocks"), "never reached"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
    )

    assert result.failures == {1: "invalid_blocks"}
    assert len(client.sent) == 2


def test_the_message_timestamps_are_kept_for_later_updates():
    digest = choose([_card(80, 7)], config=CONFIG)
    client = _FakeClient(["ts-summary", "1788393342.110719"])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=22, weights=WEIGHTS, origin=None, pause=0
    )
    assert result.posted[7] == "1788393342.110719"


def test_push_result_starts_empty():
    empty = PushResult()
    assert empty.summary_ts is None
    assert empty.pushed_lead_ids == []
    assert empty.failures == {}


def test_the_failed_flag_reaches_the_summary_card():
    digest = choose([], config=CONFIG, rng=random.Random(0))
    client = _FakeClient(["ts-summary"])

    post_digest(
        client, "C123", digest, run_id=27, company_count=0, weights=WEIGHTS, origin=None, failed=True, pause=0
    )
    assert "Every harvest in this run failed" in str(client.sent[0]["attachments"][0]["blocks"])


def test_a_link_slack_refuses_to_give_is_none_not_a_crash():

    class _Client:
        def chat_getPermalink(self, **kwargs):  # noqa: N802 - Slack SDK method name
            raise _error("message_not_found")

    class _Ok:
        def chat_getPermalink(self, **kwargs):  # noqa: N802 - Slack SDK method name
            return {"permalink": f"https://x/{kwargs['channel']}/{kwargs['message_ts']}"}

    assert permalink(_Client(), "C1", "1.0") is None
    assert permalink(_Ok(), "C1", "1.0") == "https://x/C1/1.0"


def test_a_network_error_on_one_card_does_not_lose_the_ones_already_sent():

    class _Timeout(_FakeClient):
        def chat_postMessage(self, **kwargs):  # noqa: N802 - Slack SDK method name
            if len(self.sent) == 2:
                self.sent.append(kwargs)
                raise TimeoutError("read timed out")
            return super().chat_postMessage(**kwargs)

    cards = [_card(80, 1), _card(70, 2), _card(65, 3)]
    digest = choose(cards, config=CONFIG, rng=random.Random(0))
    client = _Timeout([])

    result = post_digest(
        client, "C123", digest, run_id=27, company_count=3, weights=WEIGHTS, origin=None, pause=0
    )

    assert result.pushed_lead_ids == [1, 3]
    assert result.failures == {2: "TimeoutError"}
