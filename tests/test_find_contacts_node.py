from __future__ import annotations

from contextlib import nullcontext
from decimal import Decimal

from triggers import contacts
from triggers.interactive_discovery.query import nodes

STATE = {"run_id": 45, "messages": ["User: run", "AI: Harvest done. run 45, completed, 8 companies found"]}
CONFIG = {"configurable": {"thread_id": "slack:C0TEST:1790126072.000100"}}


def test_a_normal_round_appends_one_line_about_what_it_found(monkeypatch):
    seen = {}

    def fake_for_run(conn, *, run_id, now):
        seen["run_id"] = run_id
        return contacts.ContactsReport(
            lead_count=8,
            companies_fetched=7,
            people_looked_up=4,
            people_matched=3,
            emails_from_people=2,
            emails_from_websites=3,
            spent_usd=Decimal("0.05205"),
        )

    monkeypatch.setattr(nodes.db, "connect", lambda: nullcontext("conn"))
    monkeypatch.setattr(nodes, "find_contacts_for_run", fake_for_run)

    out = nodes.find_contacts(STATE, CONFIG)

    assert seen["run_id"] == 45
    assert out == {
        "messages": [
            "AI: Contact lookup: 8 leads getting a card, 7 company profiles, 4 people looked up (3 "
            "matched), 5 emails, spent $0.05205"
        ]
    }


def test_the_cap_and_actor_errors_are_mentioned(monkeypatch):
    report = contacts.ContactsReport(
        lead_count=3,
        blocked_by_cap="$9.99 already spent this period",
        actor_errors={"person_email": "TimeoutError: x"},
    )
    monkeypatch.setattr(nodes.db, "connect", lambda: nullcontext("conn"))
    monkeypatch.setattr(nodes, "find_contacts_for_run", lambda conn, *, run_id, now: report)

    text = nodes.find_contacts(STATE, CONFIG)["messages"][0]

    assert "Over the monthly cap, so the paid lookups were skipped: $9.99 already spent this period" in text
    assert "One step failed and was skipped" in text


def test_an_error_does_not_escape_so_the_cards_still_go_out(monkeypatch):

    def broken():
        raise ConnectionError("the database dropped the connection")

    monkeypatch.setattr(nodes.db, "connect", broken)

    out = nodes.find_contacts(STATE, CONFIG)

    assert out == {
        "messages": [
            "AI: Contact lookup failed (ConnectionError); the cards have no contact details this time"
        ]
    }
