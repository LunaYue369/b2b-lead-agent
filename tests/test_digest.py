from __future__ import annotations

import pytest

from models import CardQuote


def _source(name: str, *, score: int = 80, status: str = "new", evidence_count: int = 1):
    from models import CardEvidence, CardSource

    return CardSource(
        display_name=name,
        status=status,
        score=score,
        icp_fit=8,
        signal_strength=8,
        seniority=7,
        moq_fit=8,
        recency=6,
        reachability=6,
        corroboration=3,
        analysis="Category: makes trackers.\nVerdict: worth contacting.",
        quotes_mean="reading one\nreading two\nreading three\nreading four",
        quotes=("q1", "q2", "q3", "q4"),
        evidence=tuple(
            CardEvidence(f"author {i}", "role", "2026-09-02", f"https://x/{i}", ())
            for i in range(evidence_count)
        ),
        evidence_texts=tuple((f"the text contains q{i + 1} here",) for i in range(evidence_count)),
    )


def test_build_cards_copies_everything_from_the_database_row():
    from triggers.digest import build_cards

    cards, skipped = build_cards({1281: _source("Tagwise Inc.")}, {})

    assert skipped == []
    assert len(cards) == 1
    card = cards[0]
    assert card.lead_id == 1281
    assert card.display_name == "Tagwise Inc."
    assert card.score == 80 and card.icp_fit == 8 and card.corroboration == 3
    assert card.analysis == "Category: makes trackers.\nVerdict: worth contacting."
    assert len(card.evidence) == 1
    assert card.evidence[0].quotes == (CardQuote("q1", "reading one"),)
    assert card.unplaced_quotes == (CardQuote("q2", "reading two"), CardQuote("q3", "reading three"))
    assert card.unpaired_means == ""


def test_means_that_do_not_pair_one_to_one_are_kept_whole():
    from dataclasses import replace

    from triggers.digest import build_cards

    source = replace(
        _source("Trailpup", evidence_count=2), quotes=("q1", "q2"), quotes_mean="One reading for all of them."
    )

    card = build_cards({1388: source}, {})[0][0]

    assert card.unpaired_means == "One reading for all of them."
    assert card.evidence[0].quotes == (CardQuote("q1", None),)
    assert card.evidence[1].quotes == (CardQuote("q2", None),)
    assert card.unplaced_quotes == ()


def test_means_written_on_one_line_are_split_by_sentence_when_the_count_matches():
    from dataclasses import replace

    from triggers.digest import build_cards

    source = replace(
        _source("Fenn House Trackers", evidence_count=2),
        quotes=("q1", "q2"),
        quotes_mean=(
            "This shows Fenn House Trackers is active in the tracker industry. This shows the founder will "
            "join the discussion."
        ),
    )

    card = build_cards({1521: source}, {})[0][0]

    assert card.unpaired_means == ""
    assert card.evidence[0].quotes == (
        CardQuote("q1", "This shows Fenn House Trackers is active in the tracker industry."),
    )
    assert card.evidence[1].quotes == (CardQuote("q2", "This shows the founder will join the discussion."),)


def test_a_lead_already_being_drafted_is_not_pushed_again():
    from triggers.digest import build_cards

    cards, skipped = build_cards({1281: _source("Tagwise Inc.", status="in_draft")}, {})

    assert cards == []
    assert skipped == ["lead=1281 Tagwise Inc. is already being drafted, skipped"]


def test_build_cards_sorts_by_score_so_the_log_is_stable():
    from triggers.digest import build_cards

    sources = {3: _source("A", score=60), 1: _source("B", score=80), 2: _source("C", score=60)}
    cards, _ = build_cards(sources, {})
    assert [c.score for c in cards] == [80, 60, 60]
    assert [c.lead_id for c in cards] == [1, 2, 3]


def test_nothing_scored_gives_no_cards_and_no_complaints():
    from triggers.digest import build_cards

    cards, skipped = build_cards({}, {})
    assert cards == [] and skipped == []


def test_push_digest_reads_everything_by_run_id_and_marks_only_what_was_sent(monkeypatch):
    import datetime as dt

    from delivery import send
    from models import RunStatus
    from persistence import discovery_db, lead_db
    from triggers import digest as digest_module
    from triggers.digest import push_digest

    sources = {
        1281: _source("Tagwise Inc.", score=80),
        1290: _source("Tagmind", score=71, status="in_draft"),
        1301: _source("Low", score=30),
    }
    got: dict = {}

    monkeypatch.setattr(lead_db, "card_sources", lambda cur, run_id: sources)
    monkeypatch.setattr(digest_module, "card_contacts", lambda cur, ids: {})
    monkeypatch.setattr(discovery_db, "run_status", lambda cur, run_id: RunStatus.FAILED)
    monkeypatch.setattr(send, "build_client", lambda: "client")
    monkeypatch.setattr(send, "read_channel", lambda: "C0TEST")

    def fake_post(client, channel, digest, **kwargs):
        got["card_ids"] = [card.lead_id for card in [*digest.a, *digest.b]]
        got.update(kwargs)
        return send.PushResult(summary_ts="1.0", posted={1281: "2.0"}, failures={})

    def fake_mark(cur, lead_ids, *, run_id, now):
        got["marked"] = (list(lead_ids), run_id)

    monkeypatch.setattr(send, "post_digest", fake_post)
    monkeypatch.setattr(lead_db, "mark_pushed", fake_mark)

    sent = push_digest(object(), run_id=31, now=dt.datetime(2026, 9, 24, 14, tzinfo=dt.UTC))

    assert sent == 1
    assert got["company_count"] == 3
    assert got["failed"] is True
    assert got["run_id"] == 31
    assert 1290 not in got["card_ids"]
    assert got["marked"] == ([1281], 31)


@pytest.fixture
def interactive_env(monkeypatch):
    import dataclasses

    from delivery import send
    from models import RunStatus
    from persistence import discovery_db, lead_db
    from triggers import digest

    env = {
        "sources": {},
        "status": RunStatus.COMPLETED,
        "already": [],
        "failures": {},
        "posted": None,
        "post_kwargs": None,
        "marked": None,
        "asked": 0,
        "harvested": 40,
        "push_below_line": False,
    }
    real_config = digest.load_card_config()

    def fake_sources(cur, run_id):
        env["asked"] += 1
        return env["sources"]

    def fake_post(client, channel, digest, **kwargs):
        env["posted"] = {band: [c.lead_id for c in getattr(digest, band)] for band in ("a", "b", "c")}
        env["post_kwargs"] = kwargs
        ok = {
            c.lead_id: f"ts{c.lead_id}"
            for c in (*digest.a, *digest.b, *digest.c)
            if c.lead_id not in env["failures"]
        }
        return send.PushResult(summary_ts="1790126080.000200", posted=ok, failures=dict(env["failures"]))

    def fake_mark(cur, lead_ids, *, run_id, now):
        env["marked"] = (list(lead_ids), run_id)

    monkeypatch.setattr(lead_db, "card_sources", fake_sources)
    monkeypatch.setattr(digest, "card_contacts", lambda cur, ids: {})
    monkeypatch.setattr(discovery_db, "run_status", lambda cur, run_id: env["status"])
    monkeypatch.setattr(lead_db, "pushed_in_run", lambda cur, run_id: env["already"])
    monkeypatch.setattr(discovery_db, "run_raw_result_count", lambda cur, run_id: env["harvested"])
    monkeypatch.setattr(send, "post_digest", fake_post)
    monkeypatch.setattr(lead_db, "mark_pushed", fake_mark)
    monkeypatch.setattr(
        digest,
        "load_card_config",
        lambda: dataclasses.replace(real_config, push_below_line=env["push_below_line"]),
    )
    return env


def _push(**overrides):
    import datetime as dt

    from triggers.digest import push_interactive

    kwargs = {"run_id": 31, "now": dt.datetime(2026, 9, 24, 14, tzinfo=dt.UTC), "origin": "https://x/root"}
    kwargs.update(overrides)
    return push_interactive(object(), "client", "C0LEADS", **kwargs)


def test_every_card_over_the_line_goes_out_with_no_quota(interactive_env):
    sources = {1: _source("A", score=80), 99: _source("In draft", score=90, status="in_draft")}
    sources.update({lead_id: _source(f"B{lead_id}", score=65) for lead_id in range(10, 22)})
    sources[50] = _source("Low score", score=45)
    interactive_env["sources"] = sources

    result = _push()

    assert interactive_env["posted"] == {"a": [1], "b": list(range(10, 22)), "c": []}
    assert interactive_env["post_kwargs"]["origin"] == "https://x/root"
    assert interactive_env["post_kwargs"]["company_count"] == 15
    assert interactive_env["marked"] == ([1, *range(10, 22)], 31)
    assert (result.analyzed, result.qualified, result.posted) == (15, 13, 13)
    assert result.summary_ts == "1790126080.000200"


def test_only_the_cards_that_went_out_are_marked(interactive_env):
    interactive_env["sources"] = {1: _source("A", score=80), 2: _source("B", score=70)}
    interactive_env["failures"] = {2: "msg_too_long"}

    result = _push()

    assert interactive_env["marked"] == ([1], 31)
    assert result.posted == 1 and result.failures == {2: "msg_too_long"}


def test_nothing_over_the_line_posts_nothing_to_the_channel(interactive_env):
    interactive_env["sources"] = {1: _source("A", score=45), 2: _source("B", score=30)}

    result = _push()

    assert interactive_env["posted"] is None and interactive_env["marked"] is None
    assert (result.analyzed, result.qualified, result.best_score) == (2, 0, 45)


def test_a_run_already_pushed_is_not_pushed_again(interactive_env):
    interactive_env["sources"] = {1: _source("A", score=80), 2: _source("B", score=70)}
    interactive_env["already"] = [1, 2]

    result = _push()

    assert interactive_env["posted"] is None and interactive_env["marked"] is None
    assert result.already_pushed == 2 and result.posted == 0


def test_a_failed_harvest_stops_before_reading_any_cards(interactive_env):
    from models import RunStatus

    interactive_env["status"] = RunStatus.FAILED

    result = _push()

    assert result.run_failed is True
    assert interactive_env["asked"] == 0 and interactive_env["posted"] is None


def test_all_analyzed_leads_in_draft_leave_no_best_score(interactive_env):
    interactive_env["sources"] = {1: _source("A", score=90, status="in_draft")}

    result = _push()

    assert (result.analyzed, result.qualified, result.best_score) == (1, 0, None)
    assert interactive_env["posted"] is None


def test_push_below_line_sends_the_cards_under_the_line_as_band_c(interactive_env):
    interactive_env["push_below_line"] = True
    interactive_env["sources"] = {
        1: _source("A", score=80),
        2: _source("Low", score=45),
        3: _source("Lower", score=12),
        4: _source("In draft", score=30, status="in_draft"),
    }

    result = _push()

    assert interactive_env["posted"] == {"a": [1], "b": [], "c": [2, 3]}
    assert interactive_env["marked"] == ([1, 2, 3], 31)
    assert (result.analyzed, result.qualified, result.posted, result.below_line) == (4, 1, 3, 2)


def test_push_below_line_still_posts_when_nothing_is_over_the_line(interactive_env):
    interactive_env["push_below_line"] = True
    interactive_env["sources"] = {1: _source("A", score=45), 2: _source("B", score=30)}

    result = _push()

    assert interactive_env["posted"] == {"a": [], "b": [], "c": [1, 2]}
    assert (result.qualified, result.posted, result.best_score) == (0, 2, 45)
    assert result.summary_ts == "1790126080.000200"
