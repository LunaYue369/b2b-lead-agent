from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

import pytest

from models import (
    CompanyProfile,
    ContactChannel,
    ContactSource,
    FoundContact,
    PersonLookup,
    SpendPurpose,
)
from persistence import contacts_db

NOW = dt.datetime(2026, 9, 27, 14, tzinfo=dt.UTC)


class FakeCursor:
    def __init__(self, results: list[list[tuple]] | None = None, rowcounts: list[int] | None = None):
        self._results = list(results or [])
        self._rowcounts = list(rowcounts or [])
        self._current: list[tuple] = []
        self.rowcount = 0
        self.inserts: list[tuple[str, dict]] = []
        self.sqls: list[str] = []

    def execute(self, sql: str, params: tuple = ()) -> None:
        text = " ".join(sql.split())
        self.sqls.append(text)

        match = re.match(r"insert into (\w+) \(([^)]*)\) values \(([^)]*)\)", text)
        if match:
            columns = [c.strip() for c in match.group(2).split(",")]
            placeholders = match.group(3).count("%s")
            assert len(columns) == placeholders == len(params), (
                f"{match.group(1)}: {len(columns)} columns, {placeholders} placeholders, {len(params)} "
                "parameters"
            )
            self.inserts.append((match.group(1), dict(zip(columns, params, strict=True))))

        self._current = self._results.pop(0) if self._results else []
        self.rowcount = self._rowcounts.pop(0) if self._rowcounts else len(self._current)

    def fetchone(self):
        return self._current[0] if self._current else None

    def fetchall(self):
        return list(self._current)


def _profile() -> CompanyProfile:
    return CompanyProfile(
        website="http://www.trailpup.com",
        employee_count=11,
        employee_count_range="2-10",
        founded_year=2022,
        location="United States",
        industries=("Music",),
        phone=None,
        raw={"name": "Trailpup"},
    )


def _lookup(matches: bool = True) -> PersonLookup:
    return PersonLookup(
        person_linkedin_url="https://www.linkedin.com/in/samhadley/",
        person_name="sam hadley",
        headline="ceo @ Trailpup - GPS collars for curious dogs",
        current_company_name="Trailpup",
        current_company_linkedin_url="https://www.linkedin.com/company/trailpup/",
        matches_lead=matches,
        raw={"firstName": "sam"},
    )


def _email_search_contact() -> FoundContact:
    return FoundContact(
        channel=ContactChannel.EMAIL,
        value="sam@trailpup.com",
        source=ContactSource.LINKEDIN_EMAIL_SEARCH,
        source_url="https://www.linkedin.com/in/samhadley/",
        email_status="risky",
        catch_all=True,
        found_in_google=True,
        quality_score=75,
    )


def test_a_profile_lands_in_the_right_columns():
    cur = FakeCursor(results=[[(3,)]])

    row_id = contacts_db.insert_company_profile(cur, 1388, _profile(), run_id=45, fetched_at=NOW)

    assert row_id == 3
    table, row = cur.inserts[0]
    assert table == "company_profiles"
    assert row["lead_id"] == 1388 and row["run_id"] == 45
    assert row["website"] == "http://www.trailpup.com"
    assert (row["employee_count"], row["employee_count_range"]) == (11, "2-10")
    assert (row["founded_year"], row["location"], row["phone"]) == (2022, "United States", None)
    assert row["industries"] == ["Music"]
    assert row["raw"] == '{"name": "Trailpup"}'
    assert row["fetched_at"] == NOW


def test_a_new_person_lookup_is_written_and_says_so():
    cur = FakeCursor(results=[[(7,)]])

    got = contacts_db.insert_person_lookup(cur, 1388, _lookup(), signal_id=5120, run_id=45, fetched_at=NOW)

    assert got == (7, True)
    assert len(cur.sqls) == 1
    _, row = cur.inserts[0]
    assert row["person_linkedin_url"] == "https://www.linkedin.com/in/samhadley/"
    assert row["headline"] == "ceo @ Trailpup - GPS collars for curious dogs"
    assert row["current_company_linkedin_url"] == "https://www.linkedin.com/company/trailpup/"
    assert (row["matches_lead"], row["signal_id"]) == (True, 5120)


def test_a_repeated_person_lookup_returns_the_old_row_and_says_it_was_not_new():
    cur = FakeCursor(results=[[], [(7,)]])

    got = contacts_db.insert_person_lookup(cur, 1388, _lookup(), signal_id=5120, run_id=46, fetched_at=NOW)

    assert got == (7, False)
    assert cur.sqls[1].startswith("select id from person_lookups")


def test_a_contact_from_email_search_keeps_all_four_confidence_columns():
    cur = FakeCursor(rowcounts=[1])

    added = contacts_db.insert_contact(
        cur, 1388, _email_search_contact(), person_lookup_id=7, run_id=45, found_at=NOW
    )

    assert added is True
    _, row = cur.inserts[0]
    assert (row["channel"], row["source"]) == ("email", "linkedin_email_search")
    assert row["person_lookup_id"] == 7
    assert (row["email_status"], row["catch_all"], row["found_in_google"], row["quality_score"]) == (
        "risky",
        True,
        True,
        75,
    )


def test_a_contact_already_there_is_reported_as_not_added():
    cur = FakeCursor(rowcounts=[0])

    added = contacts_db.insert_contact(
        cur, 1388, _email_search_contact(), person_lookup_id=7, run_id=46, found_at=NOW
    )

    assert added is False
    assert "on conflict (lead_id, channel, lower(value), source) do nothing" in cur.sqls[0]


def test_spend_goes_in_as_decimal():
    cur = FakeCursor()

    contacts_db.record_spend(
        cur,
        actor="harvestapi/linkedin-company",
        purpose=SpendPurpose.COMPANY_PROFILE,
        item_count=1,
        cost_usd=Decimal("0.00405"),
        run_id=45,
        lead_id=1388,
        called_at=NOW,
    )

    _, row = cur.inserts[0]
    assert row["cost_usd"] == Decimal("0.00405") and isinstance(row["cost_usd"], Decimal)
    assert (row["actor"], row["purpose"], row["item_count"]) == (
        "harvestapi/linkedin-company",
        "company_profile",
        1,
    )


def test_spend_passed_as_float_is_refused():
    cur = FakeCursor()

    with pytest.raises(TypeError, match="Decimal"):
        contacts_db.record_spend(
            cur,
            actor="harvestapi/linkedin-company",
            purpose=SpendPurpose.COMPANY_PROFILE,
            item_count=1,
            cost_usd=0.004,
            run_id=45,
            lead_id=1388,
            called_at=NOW,
        )
    assert cur.sqls == []


def test_spend_since_with_nothing_spent_is_zero_decimal():
    cur = FakeCursor(results=[[(0,)]])

    total = contacts_db.spend_since(cur, since=NOW)

    assert total == Decimal("0") and isinstance(total, Decimal)
    assert "runs" not in cur.sqls[0]


def test_reading_nothing_sends_no_sql():
    cur = FakeCursor()

    assert contacts_db.latest_profiles(cur, []) == {}
    assert contacts_db.person_lookups_for(cur, []) == {}
    assert contacts_db.contacts_for(cur, []) == {}
    assert cur.sqls == []


def test_latest_profiles_turns_rows_back_into_profiles():
    cur = FakeCursor(
        results=[
            [
                (
                    1388,
                    "http://www.trailpup.com",
                    11,
                    "2-10",
                    2022,
                    "United States",
                    ["Music"],
                    None,
                    {"name": "Trailpup"},
                ),
                (1355, None, None, None, None, None, None, None, {}),
            ]
        ]
    )

    got = contacts_db.latest_profiles(cur, [1355, 1388, 1388])

    assert got[1388] == _profile()
    assert got[1355].industries == ()
    assert "distinct on (lead_id)" in cur.sqls[0]
    assert "order by lead_id, fetched_at desc, id desc" in cur.sqls[0]


def test_contacts_for_keeps_the_order_the_database_gives_and_turns_enums_back():
    cur = FakeCursor(
        results=[
            [
                (
                    13,
                    1388,
                    7,
                    "email",
                    "sam@trailpup.com",
                    "linkedin_email_search",
                    "https://www.linkedin.com/in/samhadley/",
                    "risky",
                    True,
                    True,
                    75,
                    NOW,
                ),
                (
                    12,
                    1388,
                    None,
                    "email",
                    "contact@trailpup.com",
                    "website",
                    "https://home.trailpup.com/",
                    None,
                    None,
                    None,
                    None,
                    NOW,
                ),
            ]
        ]
    )

    got = contacts_db.contacts_for(cur, [1388])

    assert [c.id for c in got[1388]] == [13, 12]
    assert got[1388][0].contact == _email_search_contact()
    assert got[1388][1].contact.source is ContactSource.WEBSITE
    assert got[1388][1].person_lookup_id is None
    assert "order by lead_id, found_at desc, id desc" in cur.sqls[0]


def test_a_source_the_code_does_not_know_blows_up_on_read():
    cur = FakeCursor(
        results=[[(12, 1388, None, "email", "a@b.com", "webiste", None, None, None, None, None, NOW)]]
    )

    with pytest.raises(ValueError):
        contacts_db.contacts_for(cur, [1388])


def test_domain_is_written_when_empty_and_free():
    cur = FakeCursor(results=[[(None,)], [], []], rowcounts=[1, 0, 1])

    got = contacts_db.set_domain_if_empty(cur, 1388, "trailpup.com")

    assert (got.outcome, got.other_lead_id) == ("written", None)
    assert cur.sqls[2].startswith("update leads set domain")
    assert "domain is null" in cur.sqls[2]


def test_a_domain_already_set_is_never_overwritten():
    cur = FakeCursor(results=[[("kovabrand.com",)]])

    got = contacts_db.set_domain_if_empty(cur, 1388, "kovatrackers.com")

    assert got.outcome == "kept"
    assert len(cur.sqls) == 1


def test_a_domain_owned_by_another_lead_is_reported_not_written():
    cur = FakeCursor(results=[[(None,)], [(1288,)]])

    got = contacts_db.set_domain_if_empty(cur, 1388, "trailpup.com")

    assert (got.outcome, got.other_lead_id) == ("taken", 1288)
    assert not any(sql.startswith("update") for sql in cur.sqls)


@pytest.mark.parametrize(
    "raw", ["Trailpup.com", "https://trailpup.com", "www.trailpup.com", "trailpup.com/about"]
)
def test_a_domain_that_is_not_normalized_is_refused(raw):
    cur = FakeCursor()

    with pytest.raises(ValueError, match="normalize the domain"):
        contacts_db.set_domain_if_empty(cur, 1388, raw)
    assert cur.sqls == []
