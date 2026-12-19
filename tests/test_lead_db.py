from __future__ import annotations

import dataclasses
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from models import (
    Assessment,
    CompanyRef,
    DeterministicScores,
    LeadStatus,
    LeadType,
    LlmAssessment,
    TriageVerdict,
)
from persistence.lead_db import (
    _IDENTITY_SELECT,
    LeadRow,
    _conflicts_with,
    card_sources,
    draft_source,
    find_lead,
    lead_states,
    pushed_in_run,
    save_assessment,
    upsert_lead,
)


class FakeCursor:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._result: list[tuple] = []
        self._next_id = 1
        self.rowcount = 0

    def execute(self, sql: str, params: tuple = ()) -> None:
        text = " ".join(sql.split())

        if text.startswith("select id, identity_kind"):
            column = text.split(" where ")[1].split(" = ")[0]
            value = params[0]
            self._result = [
                (
                    row["id"],
                    row["identity_kind"],
                    row["identity_value"],
                    row["linkedin_company_id"],
                    row["linkedin_slug"],
                    row["domain"],
                    row["normalized_name"],
                )
                for row in self.rows
                if row[column] == value
            ]
            return

        if text.startswith("insert into leads"):
            kind, value, li_id, slug, domain, normalized, display, run_id = params
            row = {
                "id": self._next_id,
                "identity_kind": kind,
                "identity_value": value,
                "linkedin_company_id": li_id,
                "linkedin_slug": slug,
                "domain": domain,
                "normalized_name": normalized,
                "display_name": display,
                "first_seen_run_id": run_id,
            }
            self._next_id += 1
            self.rows.append(row)
            self._result = [(row["id"],)]
            return

        if text.startswith("update leads"):
            li_id, slug, domain, kind, value, lead_id = params
            row = next(r for r in self.rows if r["id"] == lead_id)
            row["linkedin_company_id"] = row["linkedin_company_id"] or li_id
            row["linkedin_slug"] = row["linkedin_slug"] or slug
            row["domain"] = row["domain"] or domain
            row["identity_kind"] = kind
            row["identity_value"] = value
            self._result = []
            return

        raise AssertionError(f"the fake cursor did not expect this SQL: {text[:90]}")

    def fetchone(self) -> tuple | None:
        return self._result[0] if self._result else None

    def fetchall(self) -> list[tuple]:
        return self._result


def _ref(name: str, li_id: str | None = None, slug: str | None = None) -> CompanyRef:
    return CompanyRef(
        name=name,
        linkedin_company_id=li_id,
        linkedin_url=f"https://www.linkedin.com/company/{slug}/" if slug else None,
        domain=None,
    )


def test_a_name_only_ref_finds_the_row_that_was_created_from_a_strong_ref():
    cur = FakeCursor()

    first, created = upsert_lead(cur, _ref("Lumora", li_id="106000010", slug="lumora"), run_id=1)
    assert created is True

    second, created = upsert_lead(cur, _ref("Lumora"), run_id=1)
    assert created is False
    assert second == first
    assert len(cur.rows) == 1


def test_a_weak_row_gets_upgraded_when_the_id_finally_shows_up():
    cur = FakeCursor()

    first, _ = upsert_lead(cur, _ref("Lumora"), run_id=1)
    second, created = upsert_lead(cur, _ref("Lumora", li_id="106000010"), run_id=2)

    assert created is False
    assert second == first
    assert len(cur.rows) == 1
    assert cur.rows[0]["linkedin_company_id"] == "106000010"
    assert cur.rows[0]["identity_kind"] == "li_id"
    assert cur.rows[0]["identity_value"] == "106000010"


def test_a_strong_row_is_not_downgraded_by_a_name_only_ref():
    cur = FakeCursor()

    upsert_lead(cur, _ref("Lumora", li_id="106000010"), run_id=1)
    assert cur.rows[0]["identity_kind"] == "li_id"

    upsert_lead(cur, _ref("Lumora"), run_id=2)

    assert cur.rows[0]["identity_kind"] == "li_id"
    assert cur.rows[0]["identity_value"] == "106000010"


def test_two_different_companies_sharing_a_name_each_get_a_row():
    cur = FakeCursor()

    first, _ = upsert_lead(cur, _ref("Lumora", li_id="106"), run_id=1)
    second, created = upsert_lead(cur, _ref("Lumora", li_id="777"), run_id=1)

    assert created is True
    assert second != first
    assert len(cur.rows) == 2
    assert {(r["identity_value"], r["linkedin_company_id"]) for r in cur.rows} == {
        ("106", "106"),
        ("777", "777"),
    }


def test_an_ambiguous_name_is_not_guessed():
    cur = FakeCursor()

    upsert_lead(cur, _ref("Lumora", li_id="106"), run_id=1)
    upsert_lead(cur, _ref("Lumora", li_id="777"), run_id=1)

    lead_id, created = upsert_lead(cur, _ref("Lumora"), run_id=1)

    assert created is True
    assert len(cur.rows) == 3
    assert cur.rows[-1]["id"] == lead_id
    assert cur.rows[-1]["identity_kind"] == "name"


def test_an_ambiguous_name_does_not_grow_a_new_row_every_run():
    cur = FakeCursor()
    upsert_lead(cur, _ref("Lumora", li_id="106"), run_id=1)
    upsert_lead(cur, _ref("Lumora", li_id="777"), run_id=1)

    first, created_first = upsert_lead(cur, _ref("Lumora"), run_id=1)
    again, created_again = upsert_lead(cur, _ref("Lumora"), run_id=2)

    assert created_first is True
    assert created_again is False
    assert again == first
    assert len(cur.rows) == 3


def test_a_stronger_level_keeps_looking_after_it_misses():
    cur = FakeCursor()

    upsert_lead(cur, _ref("Fernway"), run_id=1)
    row = find_lead(cur, _ref("Fernway", li_id="72000004"))

    assert row is not None
    assert row.identity_kind == "name"


def _row(**kwargs) -> LeadRow:
    base = LeadRow(
        id=1,
        identity_kind="li_id",
        identity_value="106",
        linkedin_company_id="106",
        linkedin_slug=None,
        domain=None,
        normalized_name="lumora",
    )
    return replace(base, **kwargs)


def test_conflict_only_counts_when_both_sides_have_a_value():
    columns = {
        "linkedin_company_id": "777",
        "linkedin_slug": None,
        "domain": None,
        "normalized_name": "lumora",
    }
    assert _conflicts_with(_row(linkedin_company_id=None), columns, matched_level=3) is False
    assert _conflicts_with(_row(linkedin_company_id="106"), columns, matched_level=3) is True


def test_a_weaker_disagreement_does_not_veto_a_stronger_match():
    columns = {
        "linkedin_company_id": "106",
        "linkedin_slug": None,
        "domain": None,
        "normalized_name": "lumora technology",
    }
    assert _conflicts_with(_row(normalized_name="lumora"), columns, matched_level=0) is False


def test_upsert_reports_whether_the_row_is_new():
    cur = FakeCursor()

    _, first = upsert_lead(cur, _ref("Lumora", li_id="106"), run_id=1)
    _, again = upsert_lead(cur, _ref("Lumora", li_id="106"), run_id=2)

    assert first is True
    assert again is False


def test_fake_cursor_refuses_sql_it_does_not_model():
    cur = FakeCursor()
    with pytest.raises(AssertionError):
        cur.execute("delete from leads")


def test_the_select_column_order_matches_leadrow():
    columns = _IDENTITY_SELECT.split("select ")[1].split(" from ")[0]
    names = [c.strip() for c in columns.split(",")]
    fields = [f.name for f in dataclasses.fields(LeadRow)]
    assert names == fields


class FakeStateCursor:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._result: list[tuple] = []
        self.rowcount = 0
        self.updates: list[tuple] = []
        self.last_sql = ""

    def add(
        self,
        lead_id: int,
        *,
        is_excluded: bool = False,
        still_cooling: bool = False,
        score: int | None = None,
        strikes: int = 0,
    ) -> None:
        self.rows.append(
            {
                "id": lead_id,
                "is_excluded": is_excluded,
                "still_cooling": still_cooling,
                "score": score,
                "cooldown_strikes": strikes,
            }
        )

    def execute(self, sql: str, params: tuple = ()) -> None:
        text = " ".join(sql.split())

        if text.startswith("select id, status = 'excluded'"):
            wanted = set(params[0])
            self._result = [
                (r["id"], r["is_excluded"], r["still_cooling"], r["score"], r["cooldown_strikes"])
                for r in self.rows
                if r["id"] in wanted
            ]
            return

        if text.startswith("update leads set score"):
            self.updates.append(params)
            self.last_sql = text
            lead_id = params[-1]
            self.rowcount = sum(1 for r in self.rows if r["id"] == lead_id)
            self._result = []
            return

        raise AssertionError(f"the fake cursor did not expect this SQL: {text[:90]}")

    def fetchone(self) -> tuple | None:
        return self._result[0] if self._result else None

    def fetchall(self) -> list[tuple]:
        return self._result


def test_lead_states_gives_every_lead_its_own_verdict():
    cur = FakeStateCursor()
    cur.add(12)
    cur.add(34, still_cooling=True, score=34, strikes=1)
    cur.add(56, score=71)
    cur.add(78, is_excluded=True, score=8)

    states = lead_states(cur, [12, 34, 56, 78])

    assert states[12].verdict is TriageVerdict.RESEARCHABLE
    assert states[34].verdict is TriageVerdict.COOLING
    assert states[56].verdict is TriageVerdict.RESEARCHABLE
    assert states[78].verdict is TriageVerdict.EXCLUDED

    assert states[12].previous_score is None
    assert states[34].previous_score == 34
    assert states[34].cooldown_strikes == 1
    assert states[12].cooldown_strikes == 0


def test_lead_states_raises_when_a_lead_is_not_in_the_table():
    cur = FakeStateCursor()
    cur.add(12)

    with pytest.raises(ValueError, match="not in the database"):
        lead_states(cur, [12, 99])


def test_lead_states_takes_repeated_ids_once():
    cur = FakeStateCursor()
    cur.add(12)

    states = lead_states(cur, [12, 12])

    assert list(states) == [12]


def test_lead_states_does_not_query_for_an_empty_list():
    cur = FakeStateCursor()
    assert lead_states(cur, []) == {}


def test_save_assessment_writes_the_seven_dimensions_and_the_cooldown_together():
    cur = FakeStateCursor()
    cur.add(12, score=34, strikes=1)
    now = datetime(2026, 9, 1, 7, 0, tzinfo=UTC)
    until = datetime(2026, 9, 29, 7, 0, tzinfo=UTC)

    save_assessment(
        cur,
        12,
        assessment=Assessment(
            llm=LlmAssessment(
                icp_fit=7,
                signal_strength=6,
                seniority=4,
                moq_fit=8,
                analysis="reason",
                evidence_quotes=("quote",),
                evidence_means="means",
            ),
            det=DeterministicScores(recency=10, reachability=6, corroboration=3),
            score=58,
        ),
        status=LeadStatus.NEW,
        cooldown_until=until,
        strikes=2,
        analyzed_at=now,
        run_id=31,
    )

    (params,) = cur.updates
    assert params == (
        58,
        7,
        6,
        4,
        8,
        "reason",
        ["quote"],
        "means",
        10,
        6,
        3,
        LeadStatus.NEW,
        until,
        2,
        now,
        31,
        12,
    )


def test_save_assessment_raises_when_the_row_is_gone():
    cur = FakeStateCursor()
    cur.add(12)

    with pytest.raises(ValueError, match="not found"):
        save_assessment(
            cur,
            99,
            assessment=Assessment(
                llm=LlmAssessment(
                    icp_fit=0,
                    signal_strength=0,
                    seniority=0,
                    moq_fit=0,
                    analysis="",
                    evidence_quotes=(),
                ),
                det=DeterministicScores(recency=0, reachability=0, corroboration=0),
                score=0,
            ),
            status=LeadStatus.EXCLUDED,
            cooldown_until=None,
            strikes=0,
            analyzed_at=datetime(2026, 9, 1, 7, 0, tzinfo=UTC),
            run_id=31,
        )


def test_save_assessment_does_not_steal_a_lead_back_from_the_draft_agent():
    sql = _save_assessment_sql()
    assert "case" in sql and "in_draft" in sql, "the status column must protect in_draft"


def _save_assessment_sql() -> str:
    cur = FakeStateCursor()
    cur.add(12)
    save_assessment(
        cur,
        12,
        assessment=Assessment(
            llm=LlmAssessment(
                icp_fit=7,
                signal_strength=6,
                seniority=4,
                moq_fit=8,
                analysis="reason",
                evidence_quotes=("quote",),
            ),
            det=DeterministicScores(recency=10, reachability=6, corroboration=3),
            score=58,
        ),
        status=LeadStatus.NEW,
        cooldown_until=datetime(2026, 9, 29, 7, 0, tzinfo=UTC),
        strikes=1,
        analyzed_at=datetime(2026, 9, 1, 7, 0, tzinfo=UTC),
        run_id=31,
    )
    return cur.last_sql


class FakeCardCursor:
    def __init__(self, results: list[list[tuple]]) -> None:
        self._results = list(results)
        self._rows: list[tuple] = []
        self.sqls: list[tuple[str, tuple]] = []

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.sqls.append((sql, params))
        self._rows = self._results.pop(0)

    def fetchall(self) -> list[tuple]:
        return self._rows

    def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None


def _lead_row(lead_id: int, name: str, *, status: str = "new", score: int = 67) -> tuple:
    return (
        lead_id,
        name,
        f"id-{lead_id}",
        status,
        score,
        8,
        8,
        8,
        8,
        6,
        2,
        3,
        "analysis",
        "means",
        ["quote one", "quote two"],
    )


def test_card_sources_groups_evidence_by_lead_and_keeps_the_newest_three():
    newest = datetime(2026, 9, 20, tzinfo=UTC)
    cur = FakeCardCursor(
        [
            [_lead_row(1281, "Tagwise Inc."), _lead_row(1290, "", status="in_draft", score=71)],
            [
                (1281, "Menon", "Founder", newest, "https://x/1", "text one", None, None),
                (1281, "Lee", "CTO", datetime(2026, 9, 18, tzinfo=UTC), None, "text two", None, None),
                (
                    1281,
                    "Park",
                    "PM",
                    datetime(2026, 9, 10, tzinfo=UTC),
                    "https://x/3",
                    "text three",
                    None,
                    None,
                ),
                (
                    1281,
                    "Ann",
                    "Ops",
                    datetime(2026, 9, 5, tzinfo=UTC),
                    "https://x/4",
                    "the repost comment",
                    "the original text",
                    "the original headline",
                ),
                (
                    1281,
                    "Old",
                    "Intern",
                    datetime(2026, 8, 1, tzinfo=UTC),
                    "https://x/5",
                    "text five",
                    None,
                    None,
                ),
            ],
        ]
    )

    got = card_sources(cur, 31)

    assert set(got) == {1281, 1290}
    assert [e.url for e in got[1281].evidence] == ["https://x/1", "https://x/3", "https://x/4"]
    assert got[1281].evidence[0].when == "2026-09-20"
    assert got[1281].evidence[0].quotes == ()
    assert got[1281].evidence_texts == (
        ("text one", "Founder"),
        ("text three", "PM"),
        ("the repost comment", "the original text", "Ops", "the original headline"),
    )
    assert got[1281].quotes == ("quote one", "quote two")
    assert got[1281].score == 67 and got[1281].corroboration == 3
    assert got[1290].evidence == () and got[1290].evidence_texts == ()
    assert got[1290].status == "in_draft"
    assert got[1290].display_name == "id-1290"
    assert cur.sqls[0][1] == (31,)
    assert "last_analyzed_run_id" in cur.sqls[0][0]
    assert cur.sqls[1][1] == ([1281, 1290],)


def test_card_sources_stops_after_one_query_when_the_run_scored_nobody():
    cur = FakeCardCursor([[]])

    assert card_sources(cur, 31) == {}
    assert len(cur.sqls) == 1


def test_draft_source_reads_the_latest_assessment_and_full_evidence():
    cur = FakeCardCursor(
        [
            [
                (
                    72,
                    "Finch Trackers just finished a Kickstarter.",
                    "the campaign just ended",
                    ["We just wrapped our Kickstarter"],
                )
            ],
            [
                (
                    2720,
                    "author",
                    "Dana Lee",
                    "Founder @ Finch Trackers",
                    datetime(2026, 9, 20, 8, 30, tzinfo=UTC),
                    "https://x/1",
                    "We just wrapped our Kickstarter.",
                    None,
                    None,
                ),
                (
                    2733,
                    "repost_mentioned",
                    "Sam Park",
                    None,
                    datetime(2026, 9, 18, tzinfo=UTC),
                    "https://x/2",
                    "Look at this",
                    "Device Weekly",
                    "Congrats to @Finch Trackers!",
                ),
            ],
        ]
    )

    got = draft_source(cur, 1289)

    assert got is not None
    assert got.score == 72
    assert got.quotes == ("We just wrapped our Kickstarter",)
    first, second = got.evidence
    assert (first.signal_id, first.lead_type, first.when) == (2720, LeadType.AUTHOR, "2026-09-20")
    assert first.lead_type.is_first_person
    assert second.lead_type == LeadType.REPOST_MENTIONED and not second.lead_type.is_first_person
    assert second.role == ""
    assert (second.reposted_author, second.reposted_text) == ("Device Weekly", "Congrats to @Finch Trackers!")
    assert cur.sqls[0][1] == (1289,)
    assert cur.sqls[1][1] == (1289, 3)


def test_draft_source_is_none_when_the_lead_does_not_exist():
    cur = FakeCardCursor([[]])

    assert draft_source(cur, 9999) is None
    assert len(cur.sqls) == 1


def test_draft_source_of_a_lead_never_scored_has_empty_quotes():
    cur = FakeCardCursor([[(None, None, None, None)], []])

    got = draft_source(cur, 1289)

    assert got is not None
    assert got.score is None and got.quotes == () and got.evidence == ()


def test_pushed_in_run_asks_by_pushed_run_id():
    cur = FakeCardCursor([[(1281,), (1287,)]])

    assert pushed_in_run(cur, 31) == [1281, 1287]
    sql, params = cur.sqls[0]
    assert "pushed_run_id = %s" in sql and params == (31,)
