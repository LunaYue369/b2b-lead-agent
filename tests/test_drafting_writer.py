from __future__ import annotations

import json
from types import SimpleNamespace

from triggers.interactive_discovery.drafting.planner import Plan, PlanSlot
from triggers.interactive_discovery.drafting.writer import (
    WriteConfig,
    build_write_messages,
    check_draft,
    compose_text,
    load_write_config,
    write_one,
)

DANA = {"name": "Dana Lee", "relation": "member", "position": "Founder", "profile_url": "https://x/dana"}
SAM = {"name": "Sam Park", "relation": "not_member", "position": None, "profile_url": "https://x/sam"}
LEAD = {
    "display_name": "Finch Trackers",
    "emails": [
        {
            "value": "hello@finch-trackers.com",
            "source": "website",
            "person_name": None,
            "email_status": None,
            "catch_all": None,
            "quality_score": None,
        }
    ],
    "people": [DANA, SAM],
}
KNOWLEDGE = {
    "profile": {"website": "https://finch-trackers.com", "founded_year": 2023},
    "assessment": {
        "score": 72,
        "analysis": "Finch Trackers just finished a Kickstarter and needs 800 units built.",
        "quotes_mean": "",
        "quotes": [],
    },
    "evidence": [
        {
            "signal_id": 2720,
            "lead_type": "author",
            "first_person": True,
            "author": "Dana Lee",
            "role": "Founder @ Finch Trackers",
            "when": "2026-09-20",
            "url": "https://x/1",
            "text": "We just wrapped our Kickstarter and are looking for a factory.",
            "reposted_author": None,
            "reposted_text": None,
        },
        {
            "signal_id": 2741,
            "lead_type": "mentioned",
            "first_person": False,
            "author": "Sam Park",
            "role": "Creator gear reviewer",
            "when": "2026-09-18",
            "url": "https://x/2",
            "text": "Tried the Finch Trackers clip-on this week.",
            "reposted_author": None,
            "reposted_text": None,
        },
    ],
    "facts": {
        "moq": {"value": 300, "unit": "units", "why_it_matters": ["Most ODMs start at 1000-5000 units."]},
        "services": {"claim": "ODM / OEM / private label", "source": "website/services"},
    },
    "avoid": [
        {
            "key": "k",
            "scope": "draft",
            "statement": "do not pretend to have come across third-party news by chance",
            "source": "s",
        }
    ],
}
PLAN = Plan(
    slots=(), language="English", tone="short and professional", unsupported=(), notes=(), ai_plans_all=False
)
CONFIG = WriteConfig(
    model="gpt-4.1",
    max_tokens=1500,
    temperature=0.3,
    request_timeout_seconds=60.0,
    max_retries=2,
    note_limit=300,
)


def _slot(form="email", recipient=DANA, opening=2720, **rest) -> PlanSlot:
    return PlanSlot(
        number=rest.get("number", 1),
        plan_version=rest.get("plan_version", 1),
        user_words="write an email to Dana",
        recipient=recipient,
        recipient_user_requested="",
        email_user_requested="",
        form=form,
        address="dana@finch-trackers.com" if form == "email" else None,
        emphasis=tuple(rest.get("emphasis", ("MOQ 300",))),
        selling_points=("moq",),
        opening=opening,
        reason="",
        ai_decides=(),
        notes=(),
        sources=(0,),
    )


def _check(slot, body, subject="Building your tracker"):
    return check_draft(slot, LEAD, KNOWLEDGE, subject, body, note_limit=300)


GOOD = "Hi Dana,\n\nCongrats on wrapping the Kickstarter. We build trackers from 300 units.\n\nBest regards,"


def test_a_good_email_passes():
    assert _check(_slot(), GOOD) == []


def test_a_number_without_a_source_is_caught():
    body = GOOD + "\nWe can ship 800 units in 30 days."

    assert _check(_slot(), body) == [
        "the numbers 30 appear in neither facts.json, the evidence nor the company profile and must not be "
        "used"
    ]


def test_a_third_party_opening_cannot_pretend_to_be_theirs():
    body = "Hi Dana,\n\nI saw your post about the clip-on tag. We build from 300 units."

    (problem,) = _check(_slot(opening=2741), body)
    assert problem.startswith(
        "the opening evidence is not the recipient's own post (it is by Sam Park), so wording like \"your "
        'post"'
    )
    assert _check(_slot(opening=2720), body) == []


def test_a_note_over_the_limit_is_caught():
    body = "Hi Dana, " + "x" * 300

    assert _check(_slot(form="linkedin_note"), body, subject="") == [
        "the connection note is 309 characters, over the limit of 300; shorten it"
    ]


def test_the_greeting_must_name_the_recipient():
    assert _check(_slot(), "Hi Sam,\n\nWe build from 300 units.") == [
        "the greeting on the first line must address Dana Lee (first name dana)"
    ]
    company = _slot(recipient=None, opening=0)
    assert _check(company, "Hi Finch Trackers team,\n\nWe build from 300 units.") == []
    assert _check(company, "Hi Dana,\n\nWe build from 300 units.") == [
        "this draft is for the team at Finch Trackers; the greeting on the first line should not name Dana"
    ]
    assert (
        _check(_slot(form="article", recipient=None, opening=0), "Small batches matter.", subject="Why") == []
    )


def test_empty_body_and_missing_subject():
    assert _check(_slot(), "  ") == ["the body is empty"]
    assert _check(_slot(), GOOD, subject="") == ["an email needs a subject"]


def test_compose_text_per_form():
    assert compose_text("email", "Hi", "Body") == "Subject: Hi\n\nBody"
    assert compose_text("article", "Title", "Body") == "Title\n\nBody"
    assert compose_text("linkedin_note", "", "Body") == "Body"


class _Client:
    def __init__(self, *answers):
        self._answers = list(answers)
        self.calls: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        subject, body = self._answers.pop(0)
        message = SimpleNamespace(content=json.dumps({"subject": subject, "body": body}), refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])


PLANNED = {"status": "planned", "version": 0, "plan_version": 0, "text": "", "feedback": "", "problems": []}


def test_write_one_rewrites_until_the_checks_pass():
    client = _Client(("Hi", GOOD + " Lead time 30 days."), ("Hi", GOOD))

    entry = write_one(client, _slot(plan_version=3), PLAN, LEAD, KNOWLEDGE, PLANNED, CONFIG)

    assert entry == {
        "status": "written",
        "version": 1,
        "plan_version": 3,
        "text": f"Subject: Hi\n\n{GOOD}",
        "feedback": "",
        "problems": [],
    }
    assert len(client.calls) == 2
    assert "the numbers 30" in client.calls[1][-1]["content"]


def test_write_one_gives_up_after_the_retries_and_keeps_the_problems():
    bad = ("Hi", "Hi Sam,\n\nWe build from 300 units.")
    client = _Client(bad, bad, bad)

    entry = write_one(client, _slot(), PLAN, LEAD, KNOWLEDGE, PLANNED, CONFIG)

    assert len(client.calls) == 3
    assert entry["problems"] == ["the greeting on the first line must address Dana Lee (first name dana)"]
    assert entry["status"] == "written"


def test_a_rewrite_gets_the_old_text_and_a_replanned_one_does_not():
    old = {
        "status": "rewrite",
        "version": 1,
        "plan_version": 1,
        "text": "Subject: Old\n\nHi Dana, old text",
        "feedback": "shorter",
        "problems": [],
    }
    rewrite = build_write_messages(
        _slot(), PLAN, LEAD, KNOWLEDGE, previous_text=old["text"], feedback="shorter", problems=()
    )
    replanned = build_write_messages(
        _slot(), PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="more casual", problems=()
    )

    assert rewrite[-1]["content"] == (
        "Previous version:\nSubject: Old\n\nHi Dana, old text\n\nThe user's feedback: shorter\n\nRevise "
        "the previous version and change only what they asked for."
    )
    assert all("old text" not in m["content"] for m in replanned)
    assert replanned[-1]["content"] == "The user's instructions for this draft (follow them): more casual"

    client = _Client(("Hi", GOOD))
    write_one(client, _slot(), PLAN, LEAD, KNOWLEDGE, old, CONFIG)
    assert "old text" in client.calls[0][-1]["content"]
    client = _Client(("Hi", GOOD))
    write_one(client, _slot(), PLAN, LEAD, KNOWLEDGE, old | {"status": "planned"}, CONFIG)
    assert all("old text" not in m["content"] for m in client.calls[0])


def test_the_brief_says_whose_words_the_opening_is():
    own = build_write_messages(_slot(), PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="", problems=())[1]
    other = build_write_messages(
        _slot(opening=2741), PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="", problems=()
    )[1]

    assert (
        "Open with this evidence (the recipient's own words, so you may say you saw their post)"
        in own["content"]
    )
    assert (
        "Open with this evidence (not the recipient's own words; say where the information came from and "
        "never pretend to have seen a post by the recipient)" in other["content"]
    )
    assert "Emphasis (the user's own words, must be in the draft): MOQ 300" in own["content"]
    assert '- low minimum order (MOQ): {"value": 300, "unit": "units"}' in own["content"]
    assert "ODM / OEM" not in own["content"]


def test_the_repo_config_loads():
    config = load_write_config()
    assert config.note_limit == 300 and config.max_retries == 2


def test_numbers_in_names_and_addresses_are_not_made_up():
    lead = LEAD | {"display_name": "3D Trackers"}
    company = _slot(recipient=None, opening=0)

    assert (
        check_draft(
            company, lead, KNOWLEDGE, "Hi", "Hi 3D Trackers team,\n\nWe build from 300 units.", note_limit=300
        )
        == []
    )


def test_writing_to_the_author_of_a_third_party_post_can_say_your_post():
    body = "Hi Sam,\n\nI saw your post about the Finch Trackers clip-on. We build from 300 units."
    to_sam = _slot(recipient=SAM, opening=2741, form="linkedin_message")

    assert _check(to_sam, body, subject="") == []
    brief = build_write_messages(to_sam, PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="", problems=())[1]
    assert (
        "Open with this evidence (the recipient's own words, so you may say you saw their post)"
        in brief["content"]
    )


def test_internal_reasons_in_facts_are_neither_shown_nor_a_source():
    brief = build_write_messages(_slot(), PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="", problems=())[
        1
    ]

    assert "why_it_matters" not in brief["content"] and "1000-5000" not in brief["content"]
    assert _check(_slot(), GOOD + " Most ODMs start at 1000-5000 units.") == [
        "the numbers 1000, 5000 appear in neither facts.json, the evidence nor the company profile and must "
        "not be used"
    ]


def test_a_draft_to_an_outsider_asks_for_introductions():
    to_sam = build_write_messages(
        _slot(recipient=SAM, opening=2741, form="linkedin_message"),
        PLAN,
        LEAD,
        KNOWLEDGE,
        previous_text="",
        feedback="",
        problems=(),
    )[1]["content"]
    to_dana = build_write_messages(
        _slot(), PLAN, LEAD, KNOWLEDGE, previous_text="", feedback="", problems=()
    )[1]["content"]

    assert (
        "Purpose of this draft: this person is not from Finch Trackers; they posted about it. Do not pitch "
        "them as a buyer." in to_sam
    )
    assert "introduce us to whoever owns product or sourcing at Finch Trackers" in to_sam
    assert "know other brands or teams looking for a manufacturing partner for this kind of device" in to_sam
    assert "Purpose of this draft" not in to_dana
