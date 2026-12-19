from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from discovery.analyzer import load_facts
from triggers.interactive_discovery.drafting import messages
from triggers.interactive_discovery.drafting.planner import (
    AI_PLAN_SCHEMA,
    SELLING_POINT_TEXT,
    AiPlan,
    AiPlanCallFailed,
    AiPlanDraft,
    Finalized,
    PlanConfig,
    _revision_text,
    ai_plan_to_state,
    build_messages,
    drafts_after_plan,
    email_listing,
    email_numbers,
    evidence_line,
    finalize_plan,
    listed_people,
    load_plan_config,
    new_entry,
    parse_ai_plan,
    person_line,
    plan_from_state,
    plan_to_state,
    previous_drafts,
    read_ai_plan,
    selling_point_keys,
    target_listing,
    untouched_changes,
)

CONFIG = PlanConfig(
    model="gpt-4.1",
    max_tokens=2000,
    temperature=0.0,
    request_timeout_seconds=30.0,
    max_drafts_per_round=4,
    default_language="English",
    default_tone="short and professional, no sales pitch",
)

ANNE_MARIE = {
    "name": "Anne-Marie Dubois",
    "relation": "member",
    "position": "Founder & CEO",
    "profile_url": "https://www.linkedin.com/in/jpdubois",
}
NOAH = {
    "name": "Noah R.",
    "relation": "not_member",
    "position": None,
    "profile_url": "https://www.linkedin.com/in/noahtaub",
}
SINGALO = {
    "name": "Singalo Group",
    "relation": "other_page",
    "position": None,
    "profile_url": "https://www.linkedin.com/company/singalo-group/",
}
RAVI = {
    "name": "Ravi Menon",
    "relation": "not_looked_up",
    "position": None,
    "profile_url": "https://www.linkedin.com/in/kmenon",
}

NEW_FERN = {
    "display_name": "New Fern Technologies",
    "emails": [
        {
            "value": "contact@newfern-inc.com",
            "source": "website",
            "person_name": None,
            "email_status": None,
            "catch_all": None,
            "quality_score": None,
        },
        {
            "value": "annemarie@newfern-inc.com",
            "source": "linkedin_email_search",
            "person_name": "Anne-Marie Dubois",
            "email_status": "risky",
            "catch_all": True,
            "quality_score": 60,
        },
    ],
    "people": [NOAH, ANNE_MARIE, SINGALO],
}
TAGWISE = {"display_name": "Tagwise Inc.", "emails": [], "people": [RAVI]}

KNOWLEDGE = {
    "profile": {"website": "https://newfern-inc.com", "tagline": "Never lose your pet again"},
    "assessment": {
        "score": 72,
        "analysis": "New Fern is building a clip-on GPS tag and asked for a partner to make 1,000 units.",
        "quotes_mean": "The founder says they are looking for a factory that takes small batches",
        "quotes": ["we need a partner for 1,000 units"],
    },
    "evidence": [
        {
            "signal_id": 2733,
            "lead_type": "mentioned",
            "first_person": False,
            "author": "Noah R.",
            "role": "Producer",
            "when": "2026-09-21",
            "url": "https://www.linkedin.com/posts/noahtaub_1",
            "text": "Had fun testing the @New Fern Technologies tag last night.",
            "reposted_author": None,
            "reposted_text": None,
        },
        {
            "signal_id": 2720,
            "lead_type": "author",
            "first_person": True,
            "author": "Anne-Marie Dubois",
            "role": "Founder & CEO @ New Fern Technologies",
            "when": "2026-09-20",
            "url": "https://www.linkedin.com/posts/jpdubois_1",
            "text": "Our GPS collar tag is ready; we need a partner for 1,000 units.",
            "reposted_author": None,
            "reposted_text": None,
        },
    ],
    "facts": load_facts(),
    "avoid": [],
}
BARE_KNOWLEDGE = KNOWLEDGE | {
    "profile": {},
    "evidence": [],
    "assessment": KNOWLEDGE["assessment"] | {"quotes": []},
}

COMPANY_LINE = "New Fern Technologies, the company itself (addressed to their team)"
NOAH_LINE = "Noah R. (not from this company, only mentioned it in a post; still worth reaching)"
AM_LINE = "Anne-Marie Dubois (Founder & CEO; works at this company)"
SINGALO_LINE = "Singalo Group (posted by another organisation, not this company; still worth reaching)"
DEFAULT_NOTES = (
    "No language given; using the default, English",
    "No tone given; using the default: short and professional, no sales pitch",
)


def _ask(**overrides) -> dict:
    base = {
        "plan_number": 0,
        "user_words": "write one",
        "recipient_user_requested": "",
        "recipient_ai_understood": 0,
        "email_user_requested": "",
        "email_ai_understood": "",
        "form_user_requested": "",
        "emphasis_user_requested": [],
        "form_ai_planned": "email",
        "selling_points_ai_planned": ["moq"],
        "opening_ai_planned": 0,
        "reason_ai_planned": "",
    }
    return base | overrides


def _added(**overrides) -> dict:
    return _ask(user_words="", form_ai_planned="article") | overrides


def _ai_plan(*drafts: dict, **overrides) -> dict:
    base = {
        "count_user_requested": 0,
        "count_user_words": "",
        "drafts": list(drafts),
        "language_user_requested": "",
        "tone_user_requested": "",
        "unsupported": [],
    }
    return base | overrides


def _finalize(*drafts: dict, lead=NEW_FERN, **overrides):
    return finalize_plan(_ai_plan(*drafts, **overrides), lead, CONFIG, previous={}, drafts={}).plan


AM_EMAIL = _ask(
    user_words="email no. 3 and stress MOQ 300",
    recipient_user_requested="no. 3",
    recipient_ai_understood=3,
    form_user_requested="email",
    emphasis_user_requested=["MOQ 300"],
    form_ai_planned="",
    opening_ai_planned=2720,
    reason_ai_planned="the founder says they need a factory for 1,000 units, so I open with that post",
)
NOAH_NOTE = _ask(
    user_words="and a connection note for Noah",
    recipient_user_requested="Noah",
    recipient_ai_understood=2,
    form_user_requested="linkedin_note",
    form_ai_planned="",
    selling_points_ai_planned=["categories"],
)
MIKE = _ask(user_words="one more for Mike", recipient_user_requested="Mike", recipient_ai_understood=-1)


def test_the_repo_config_loads():
    assert load_plan_config() == CONFIG


def test_every_property_is_listed_in_required():
    outer = AI_PLAN_SCHEMA["schema"]
    item = outer["properties"]["drafts"]["items"]
    assert set(outer["required"]) == set(outer["properties"])
    assert set(item["required"]) == set(item["properties"])
    assert item["additionalProperties"] is False


def test_every_selling_point_has_a_chinese_name():
    assert set(selling_point_keys(KNOWLEDGE)) == set(SELLING_POINT_TEXT)


def test_target_listing_puts_the_company_first():
    assert target_listing(NEW_FERN) == (f"1. {COMPANY_LINE}\n2. {NOAH_LINE}\n3. {AM_LINE}\n4. {SINGALO_LINE}")


def test_the_companys_own_page_does_not_take_a_number():
    own_page = {"name": "New Fern Technologies", "relation": "own_page", "position": None, "profile_url": "u"}
    lead = NEW_FERN | {"people": [own_page, ANNE_MARIE]}

    assert listed_people(lead) == [ANNE_MARIE]
    assert target_listing(lead) == f"1. {COMPANY_LINE}\n2. {AM_LINE}"


LINES = [
    "AI: What outreach should I write for New Fern Technologies? …",
    "User: write three, email no. 3 and stress MOQ 300, send it to jp@newfern-inc.com",
]


def _parse(payload: dict, lines=LINES, lead=NEW_FERN, knowledge=KNOWLEDGE, revising=False) -> AiPlan:
    return parse_ai_plan(payload, lines, lead, knowledge, revising=revising)


def test_parse_a_good_answer():
    payload = _ai_plan(
        AM_EMAIL | {"recipient_user_requested": " no. 3 ", "emphasis_user_requested": ["MOQ 300", " "]},
        count_user_requested=3,
        count_user_words="write three",
    )

    assert _parse(payload) == AiPlan(
        count_user_requested=3,
        count_user_words="write three",
        drafts=(
            AiPlanDraft(
                plan_number=0,
                user_words="email no. 3 and stress MOQ 300",
                recipient_user_requested="no. 3",
                recipient_ai_understood=3,
                email_user_requested="",
                email_ai_understood="",
                form_user_requested="email",
                emphasis_user_requested=("MOQ 300",),
                form_ai_planned="",
                selling_points_ai_planned=("moq",),
                opening_ai_planned=2720,
                reason_ai_planned=(
                    "the founder says they need a factory for 1,000 units, so I open with that post"
                ),
            ),
        ),
        language_user_requested="",
        tone_user_requested="",
        unsupported=(),
    )


def test_user_words_survive_spaces_punctuation_and_case():
    payload = _ai_plan(AM_EMAIL | {"user_words": "Email no.3 and stress moq 300."})

    assert _parse(payload).drafts[0].recipient_ai_understood == 3


def test_an_email_the_user_said_is_kept():
    payload = _ai_plan(AM_EMAIL | {"email_user_requested": "jp@newfern-inc.com"})

    assert _parse(payload).drafts[0].email_user_requested == "jp@newfern-inc.com"


@pytest.mark.parametrize(
    ("draft", "match"),
    [
        ({"recipient_ai_understood": 5}, "the list only goes up to no. 4"),
        ({"recipient_ai_understood": -2}, "the list only goes up to no. 4"),
        ({"recipient_ai_understood": True}, "the list only goes up to no. 4"),
        ({"form_user_requested": "wechat"}, "only .* are valid"),
        ({"user_words": "one for Mike please"}, "cannot be found"),
        ({"email_user_requested": "contact@newfern-inc.com"}, "was never said by the user"),
    ],
    ids=[
        "pick-past-the-list",
        "pick-below-minus-one",
        "pick-is-a-bool",
        "unknown-form",
        "made-up-draft",
        "made-up-email",
    ],
)
def test_parse_refuses_a_draft_that_would_go_wrong(draft, match):
    with pytest.raises(AiPlanCallFailed, match=match):
        _parse(_ai_plan(AM_EMAIL | draft))


def test_user_words_only_count_what_the_user_said():
    payload = _ai_plan(AM_EMAIL | {"user_words": "What outreach should I write for New Fern Technologies"})

    with pytest.raises(AiPlanCallFailed, match="cannot be found"):
        _parse(payload)


@pytest.mark.parametrize("words", ["", "write five"], ids=["no-words", "words-never-said"])
def test_a_count_without_the_users_words_is_dropped(words):
    parsed = _parse(_ai_plan(AM_EMAIL, count_user_requested=5, count_user_words=words))

    assert (parsed.count_user_requested, parsed.count_user_words) == (0, "")


def test_parse_refuses_a_negative_count():
    with pytest.raises(AiPlanCallFailed, match="count_user_requested"):
        _parse(_ai_plan(AM_EMAIL, count_user_requested=-1))


@pytest.mark.parametrize("where", ["outer", "draft"])
def test_parse_refuses_a_missing_key(where):
    payload = _ai_plan(dict(AM_EMAIL))
    if where == "outer":
        del payload["count_user_words"]
        key = "count_user_words"
    else:
        del payload["drafts"][0]["selling_points_ai_planned"]
        key = "selling_points_ai_planned"

    with pytest.raises(AiPlanCallFailed, match=key):
        _parse(payload)


def test_to_state_dict_round_trips():
    parsed = _parse(_ai_plan(AM_EMAIL, _added(), count_user_requested=3, count_user_words="write three"))

    assert _parse(ai_plan_to_state(parsed)) == parsed


def test_parse_treats_minus_one_without_words_as_not_said():
    payload = _ai_plan(AM_EMAIL | {"recipient_user_requested": "", "recipient_ai_understood": -1})

    assert _parse(payload).drafts[0].recipient_ai_understood == 0


def test_parse_treats_zero_with_words_as_unknown():
    lines = ["User: write three: email Anne-Marie and stress MOQ 300, and one more for Mike"]
    payload = _ai_plan(MIKE | {"recipient_ai_understood": 0})

    (draft,) = _parse(payload, lines=lines).drafts
    assert draft.recipient_ai_understood == -1
    (slot,) = finalize_plan(
        ai_plan_to_state(_parse(payload, lines=lines)), NEW_FERN, CONFIG, previous={}, drafts={}
    ).plan.slots
    assert slot.notes[0].startswith('"Mike" is not on the list')


def test_what_the_plan_said_is_not_what_the_user_said():
    lines = [
        "User: email no. 3 and stress MOQ 300",
        "AI: OK, 1 for New Fern Technologies:\nDraft 1: email → …\n  Selling points (my pick): low minimum "
        "order (MOQ)\n"
        "Language: English\nTone: short and professional, no sales pitch",
        "User: make draft 1 a LinkedIn message",
    ]
    payload = _ai_plan(
        AM_EMAIL | {"emphasis_user_requested": ["MOQ 300", "low minimum order (MOQ)"]},
        language_user_requested="English",
        tone_user_requested="short and professional, no sales pitch",
    )
    payload["drafts"][0]["user_words"] = "email no. 3 and stress MOQ 300"

    parsed = _parse(payload, lines=lines)

    assert (parsed.language_user_requested, parsed.tone_user_requested) == ("", "")
    assert parsed.drafts[0].emphasis_user_requested == ("MOQ 300",)


def test_parse_refuses_an_email_number_not_on_the_card():
    with pytest.raises(AiPlanCallFailed, match="the card only has email numbers"):
        _parse(_ai_plan(AM_EMAIL | {"email_ai_understood": "1-2"}))


def test_parse_refuses_an_email_number_without_the_users_words():
    with pytest.raises(AiPlanCallFailed, match="without copying the user's words"):
        _parse(_ai_plan(AM_EMAIL | {"email_ai_understood": "1-1"}))


@pytest.mark.parametrize(
    ("draft", "match"),
    [
        ({"selling_points_ai_planned": ["cheap_price"]}, "are not keys of facts.json"),
        ({"selling_points_ai_planned": ["_todo"]}, "are not keys of facts.json"),
        ({"selling_points_ai_planned": []}, "has no selling point"),
        ({"opening_ai_planned": 9999}, "this company's evidence only has"),
        ({"opening_ai_planned": True}, "this company's evidence only has"),
        ({"form_user_requested": "", "form_ai_planned": ""}, "form_ai_planned is empty"),
    ],
    ids=[
        "unknown-selling-point",
        "underscore-key",
        "no-selling-point",
        "unknown-evidence",
        "evidence-is-a-bool",
        "nobody-picked-a-form",
    ],
)
def test_parse_refuses_what_ai_made_up(draft, match):
    with pytest.raises(AiPlanCallFailed, match=match):
        _parse(_ai_plan(AM_EMAIL | draft))


def test_no_form_is_fine_when_the_user_named_an_email():
    ask = AM_EMAIL | {"form_user_requested": "", "email_user_requested": "jp@newfern-inc.com"}

    assert _parse(_ai_plan(ask)).drafts[0].form_ai_planned == ""


def test_an_evidence_free_company_only_takes_zero():
    (draft,) = _parse(_ai_plan(_ask(user_words="write three")), knowledge=BARE_KNOWLEDGE).drafts
    assert draft.opening_ai_planned == 0
    with pytest.raises(AiPlanCallFailed, match="this company's evidence only has"):
        _parse(_ai_plan(_ask(user_words="write three", opening_ai_planned=2720)), knowledge=BARE_KNOWLEDGE)


def test_an_added_draft_ignores_what_the_user_half_says():
    payload = _ai_plan(
        _added(recipient_user_requested="Noah", recipient_ai_understood=2, form_user_requested="email")
    )

    (draft,) = _parse(payload, lines=["User: go ahead"]).drafts
    assert (draft.recipient_user_requested, draft.recipient_ai_understood, draft.form_user_requested) == (
        "",
        0,
        "",
    )
    assert draft.form_ai_planned == "article"


def test_added_drafts_go_after_what_the_user_said():
    parsed = _parse(_ai_plan(_added(), AM_EMAIL))

    assert [d.user_words for d in parsed.drafts] == ["email no. 3 and stress MOQ 300", ""]


def test_nothing_said_and_nothing_added_is_refused():
    with pytest.raises(AiPlanCallFailed, match="specified no draft"):
        _parse(_ai_plan(), lines=["User: go ahead"])


class _FakeClient:
    def __init__(self, content, *, finish_reason="stop"):
        self._content = content
        self._finish_reason = finish_reason
        self.kwargs: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        message = SimpleNamespace(content=self._content, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self._finish_reason, message=message)])


def test_read_plan_sends_the_card_the_knowledge_and_the_conversation():
    client = _FakeClient(json.dumps(_ai_plan(AM_EMAIL | {"recipient_ai_understood": 4})))

    got = read_ai_plan(
        client, LINES, NEW_FERN, KNOWLEDGE, feedback="", previous=[], drafts={}, plan={}, config=CONFIG
    )

    assert got.drafts[0].recipient_ai_understood == 4
    sent = client.kwargs[0]
    assert sent["response_format"]["json_schema"] is AI_PLAN_SCHEMA
    assert (sent["timeout"], sent["max_tokens"]) == (30.0, 2000)
    assert sent["messages"][1]["content"] == (
        "Company: New Fern Technologies\n"
        f"People and addresses:\n1. {COMPANY_LINE}\n2. {NOAH_LINE}\n3. {AM_LINE}\n4. {SINGALO_LINE}\n"
        "Emails on the card:\n1-1 contact@newfern-inc.com\n"
        "3-1 annemarie@newfern-inc.com (Anne-Marie Dubois's)"
    )
    knowledge = sent["messages"][2]["content"]
    assert "Why this lead was pushed (score 72): New Fern is building a clip-on GPS tag" in knowledge
    assert "Quotes used for scoring: we need a partner for 1,000 units" in knowledge
    assert (
        "[2720] post by Anne-Marie Dubois (Founder & CEO @ New Fern Technologies) on 2026-09-20, "
        "first-person: "
        "Our GPS collar tag is ready; we need a partner for 1,000 units."
    ) in knowledge
    assert "[2733] post by Noah R. (Producer) on 2026-09-21, third-party:" in knowledge
    assert (
        "selling points may only come from these keys: moq, categories, services, certifications, company, "
        "product_families"
    ) in knowledge
    assert sent["messages"][3]["content"] == "\n".join(LINES)


def test_build_messages_for_a_bare_company():
    lead = {"display_name": "Tagwise Inc.", "emails": [], "people": []}

    sent = build_messages(
        ["User: go ahead"], lead, BARE_KNOWLEDGE, feedback="", previous=[], drafts={}, plan={}
    )

    assert sent[1]["content"] == (
        "Company: Tagwise Inc.\nPeople and addresses:\n1. Tagwise Inc., the company itself (addressed to "
        "their team)\n"
        "Emails on the card:\n(none)"
    )
    assert sent[2]["content"].startswith("Company profile: (not fetched)\n")
    assert "Evidence (to cite one in the opening, use the number in front):\n(none)" in sent[2]["content"]
    assert "Quotes used for scoring" not in sent[2]["content"]


@pytest.mark.parametrize(
    ("client", "match"),
    [
        (_FakeClient("{}", finish_reason="length"), "cut off"),
        (_FakeClient("not json"), "not valid JSON"),
        (_FakeClient("[]"), "not an object"),
        (_FakeClient(None), "returned no content"),
    ],
    ids=["truncated", "not-json", "not-an-object", "no-content"],
)
def test_read_plan_fails_loudly(client, match):
    with pytest.raises(AiPlanCallFailed, match=match):
        read_ai_plan(
            client,
            ["User: go ahead"],
            NEW_FERN,
            KNOWLEDGE,
            feedback="",
            previous=[],
            drafts={},
            plan={},
            config=CONFIG,
        )


def test_two_clear_drafts():
    plan = _finalize(AM_EMAIL, NOAH_NOTE)

    first, second = plan.slots
    assert (first.number, first.form, first.address) == (1, "email", "annemarie@newfern-inc.com")
    assert first.recipient == ANNE_MARIE and first.emphasis == ("MOQ 300",) and first.notes == ()
    assert (first.selling_points, first.opening, first.ai_decides) == (("moq",), 2720, ())
    assert (second.number, second.form, second.address) == (2, "linkedin_note", None)
    assert second.notes == (f"{NOAH_LINE}; writing to them anyway",)
    assert plan.notes == DEFAULT_NOTES
    assert plan.ai_plans_all is False


def test_email_to_someone_without_their_own_address_goes_to_the_public_one():
    (slot,) = _finalize(NOAH_NOTE | {"form_user_requested": "email"}).slots

    assert slot.address == "contact@newfern-inc.com"
    assert (
        "No email found for Noah R.; sending to the public address on the website, contact@newfern-inc.com"
        in slot.notes
    )


def test_email_to_number_one_goes_to_the_public_address():
    ask = _ask(
        user_words="send to the website address", recipient_ai_understood=1, form_user_requested="email"
    )

    (slot,) = _finalize(ask).slots

    assert (slot.recipient, slot.address, slot.notes) == (None, "contact@newfern-inc.com", ())


def test_no_recipient_means_the_company():
    (slot,) = _finalize(_ask(user_words="write an email", form_user_requested="email")).slots

    assert (slot.recipient, slot.address) == (None, "contact@newfern-inc.com")
    assert slot.notes == (f"No recipient given; writing to {COMPANY_LINE}",)


def test_linkedin_to_the_company_is_written_with_a_note():
    ask = _ask(
        user_words="send them a LinkedIn message",
        recipient_ai_understood=1,
        form_user_requested="linkedin_message",
    )

    (slot,) = _finalize(ask).slots

    assert slot.recipient is None
    assert slot.notes == (
        "A LinkedIn message goes to one person or a company page; this one is addressed to the company and "
        "you decide who receives it",
    )


def test_no_form_uses_what_ai_planned():
    ask = _ask(user_words="one for no. 3", recipient_ai_understood=3, form_ai_planned="linkedin_message")

    (slot,) = _finalize(ask).slots

    assert (slot.form, slot.ai_decides, slot.recipient) == ("linkedin_message", ("form",), ANNE_MARIE)


def test_the_users_form_wins_over_what_ai_planned():
    (slot,) = _finalize(AM_EMAIL | {"form_ai_planned": "linkedin_note"}).slots

    assert (slot.form, slot.ai_decides) == ("email", ())


def test_an_article_is_written_to_the_company():
    plain, named = _finalize(
        _ask(
            user_words="write an article about small batches",
            form_user_requested="article",
            emphasis_user_requested=["small batches"],
        ),
        _ask(user_words="an article for no. 3", recipient_ai_understood=3, form_user_requested="article"),
    ).slots

    assert (plain.recipient, plain.address, plain.notes) == (None, None, ())
    assert named.recipient is None
    assert named.notes == (
        "An article is not addressed to a person; it is written about New Fern Technologies as a company",
    )


def test_no_email_at_all_still_writes_the_email():
    ask = _ask(user_words="email Ravi", recipient_ai_understood=2, form_user_requested="email")

    (slot,) = _finalize(ask, lead=TAGWISE).slots

    assert (slot.form, slot.address, slot.recipient) == ("email", None, RAVI)
    assert slot.notes == (
        "No email was found for this company; the email is written anyway and you will need to find an "
        "address before sending",
    )


def test_an_unknown_person_goes_to_the_company_with_a_note():
    (_jp, slot) = _finalize(AM_EMAIL, MIKE).slots

    assert (slot.recipient, slot.address) == (None, "contact@newfern-inc.com")
    assert slot.notes == (
        f'"Mike" is not on the list, so this one goes to {COMPANY_LINE} for now; tell me which number on '
        "the list you meant and I will change it",
    )


def test_an_unknown_person_with_a_picked_email_goes_to_the_emails_owner():
    ask = MIKE | {"form_user_requested": "email", "email_user_requested": "3-1", "email_ai_understood": "3-1"}

    (slot,) = _finalize(ask).slots

    assert slot.recipient == ANNE_MARIE
    assert '"Mike" is not on the list; writing to the owner of this address, Anne-Marie Dubois' in slot.notes


def test_an_email_not_on_the_card_is_sent_as_said():
    (slot,) = _finalize(
        AM_EMAIL | {"email_user_requested": "jp@newfern-inc.com", "email_ai_understood": "-1"}
    ).slots

    assert (slot.address, slot.recipient) == ("jp@newfern-inc.com", ANNE_MARIE)
    assert "jp@newfern-inc.com is not an address on the card; sending there as you asked" in slot.notes


def test_a_described_email_falls_back_to_the_default():
    ask = _ask(
        user_words="send to the sales one",
        email_user_requested="the sales one",
        email_ai_understood="-1",
        form_ai_planned="",
    )

    (slot,) = _finalize(ask).slots

    assert (slot.form, slot.ai_decides, slot.address) == ("email", (), "contact@newfern-inc.com")
    assert slot.notes == (
        f"No recipient given; writing to {COMPANY_LINE}",
        'Could not tell which address "the sales one" is; defaulting to contact@newfern-inc.com. Give the '
        "email number to change it",
    )


TWO_SITE = NEW_FERN | {
    "emails": [
        NEW_FERN["emails"][0],
        NEW_FERN["emails"][0] | {"value": "sales@newfern-inc.com"},
        NEW_FERN["emails"][1],
    ]
}


def test_email_numbers_group_by_owner():
    assert [(n, o, e["value"]) for n, o, e in email_numbers(TWO_SITE)] == [
        ("1-1", 1, "contact@newfern-inc.com"),
        ("1-2", 1, "sales@newfern-inc.com"),
        ("3-1", 3, "annemarie@newfern-inc.com"),
    ]
    assert target_listing(TWO_SITE) == target_listing(NEW_FERN)


def test_an_email_whose_owner_is_not_listed_hangs_under_the_company():
    lead = NEW_FERN | {"people": [NOAH]}

    assert email_listing(lead) == (
        "1-1 contact@newfern-inc.com\n1-2 annemarie@newfern-inc.com (Anne-Marie Dubois's)"
    )


def test_the_second_site_email_is_used_when_picked():
    ask = _ask(
        user_words="write them one using the second website address",
        recipient_ai_understood=1,
        email_user_requested="the second website address",
        email_ai_understood="1-2",
        form_user_requested="email",
    )

    (slot,) = _finalize(ask, lead=TWO_SITE).slots

    assert (slot.address, slot.recipient, slot.notes) == ("sales@newfern-inc.com", None, ())


def test_picking_a_persons_email_picks_the_person_and_the_form():
    ask = _ask(
        user_words="send it to 3-1", email_user_requested="3-1", email_ai_understood="3-1", form_ai_planned=""
    )

    (slot,) = _finalize(ask).slots

    assert (slot.recipient, slot.form, slot.address, slot.ai_decides) == (
        ANNE_MARIE,
        "email",
        "annemarie@newfern-inc.com",
        (),
    )


def test_an_email_on_the_card_picks_its_owner():
    ask = _ask(
        user_words="send it to annemarie@newfern-inc.com",
        email_user_requested="AnneMarie@newfern-inc.com",
        form_user_requested="email",
    )

    (slot,) = _finalize(ask).slots

    assert (slot.recipient, slot.address) == (ANNE_MARIE, "annemarie@newfern-inc.com")


def test_two_public_emails_to_the_company_are_two_drafts():
    first = _ask(
        user_words="send to 1-1",
        email_user_requested="1-1",
        email_ai_understood="1-1",
        form_user_requested="email",
    )
    second = _ask(
        user_words="and send to 1-2",
        email_user_requested="1-2",
        email_ai_understood="1-2",
        form_user_requested="email",
    )

    plan = _finalize(first, second, lead=TWO_SITE)

    assert [s.address for s in plan.slots] == ["contact@newfern-inc.com", "sales@newfern-inc.com"]


def test_an_email_of_someone_else_gets_a_note():
    ask = NOAH_NOTE | {
        "form_user_requested": "email",
        "email_user_requested": "3-1",
        "email_ai_understood": "3-1",
    }

    (slot,) = _finalize(ask).slots

    assert (slot.recipient, slot.address) == (NOAH, "annemarie@newfern-inc.com")
    assert (
        "annemarie@newfern-inc.com is Anne-Marie Dubois's address while the greeting is for Noah R.; "
        "sending as you asked"
    ) in slot.notes


def test_a_persons_email_for_the_company_gets_a_note():
    ask = _ask(
        user_words="write to their team, send it to 3-1",
        recipient_ai_understood=1,
        email_user_requested="3-1",
        email_ai_understood="3-1",
        form_user_requested="email",
    )

    (slot,) = _finalize(ask).slots

    assert (slot.recipient, slot.address) == (None, "annemarie@newfern-inc.com")
    assert (
        "annemarie@newfern-inc.com is Anne-Marie Dubois's address "
        "while the greeting is for New Fern Technologies as a company; sending as you asked"
    ) in slot.notes


def test_nothing_said_takes_what_ai_added():
    plan = _finalize(_added(), _added(form_ai_planned="email"))

    assert plan.ai_plans_all
    assert [(s.number, s.form, s.recipient, s.user_words) for s in plan.slots] == [
        (1, "article", None, ""),
        (2, "email", None, ""),
    ]
    assert plan.slots[1].notes == ()
    assert plan.notes == DEFAULT_NOTES


def test_nothing_said_still_caps_what_ai_added():
    plan = _finalize(*[_added() for _ in range(5)])

    assert len(plan.slots) == 4


def _five_asks() -> list[dict]:
    return [
        AM_EMAIL,
        NOAH_NOTE,
        _ask(user_words="email Noah", recipient_ai_understood=2, form_user_requested="email"),
        _ask(
            user_words="a LinkedIn message for Singalo",
            recipient_ai_understood=4,
            form_user_requested="linkedin_message",
        ),
        _ask(user_words="a note for no. 3", recipient_ai_understood=3, form_user_requested="linkedin_note"),
    ]


def test_too_many_drafts_keep_the_first_four():
    plan = _finalize(*_five_asks())

    assert [s.number for s in plan.slots] == [1, 2, 3, 4]
    assert plan.slots[3].recipient == SINGALO
    assert "At most 4 drafts per round; writing the first 4 now, the rest next round" in plan.notes


def test_a_count_above_the_limit_is_capped():
    plan = _finalize(*_five_asks()[:4], _added(), count_user_requested=6)

    assert len(plan.slots) == 4
    assert "You asked for 6 drafts; at most 4 per round, so this round has 4" in plan.notes


def test_said_three_heard_two_takes_one_added():
    plan = _finalize(AM_EMAIL, NOAH_NOTE, _added(), _added(form_ai_planned="email"), count_user_requested=3)

    third = plan.slots[2]
    assert len(plan.slots) == 3
    assert (third.number, third.user_words, third.form, third.recipient) == (3, "", "article", None)
    assert "You asked for 3 drafts and described 2; I decide the other 1" in plan.notes


def test_said_three_heard_two_but_ai_added_none():
    plan = _finalize(AM_EMAIL, NOAH_NOTE, count_user_requested=3)

    assert len(plan.slots) == 2
    assert "You asked for 3 drafts and described 2; I added 0, 2 in total" in plan.notes


def test_said_one_heard_two_writes_both():
    plan = _finalize(AM_EMAIL, NOAH_NOTE, count_user_requested=1)

    assert len(plan.slots) == 2
    assert "You asked for 1 drafts but I heard 2; writing 2" in plan.notes


def test_added_drafts_are_dropped_when_the_user_was_clear():
    plan = _finalize(AM_EMAIL, _added())

    assert [s.user_words for s in plan.slots] == ["email no. 3 and stress MOQ 300"]


def test_the_same_draft_said_twice_is_merged():
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the email to no. 3",
        "emphasis_user_requested": ["firmware"],
        "selling_points_ai_planned": ["product_families"],
        "opening_ai_planned": 2733,
        "reason_ai_planned": "",
    }

    plan = _finalize(AM_EMAIL, NOAH_NOTE, again)

    assert [s.number for s in plan.slots] == [1, 2]
    merged = plan.slots[0]
    assert merged.emphasis == ("MOQ 300", "firmware")
    assert merged.selling_points == ("moq", "product_families")
    assert (merged.opening, merged.reason) == (
        2720,
        "the founder says they need a factory for 1,000 units, so I open with that post",
    )
    assert merged.user_words == "email no. 3 and stress MOQ 300; also mention firmware in the email to no. 3"
    assert "Draft 3 and draft 1 are the same email to Anne-Marie Dubois; merged into one" in plan.notes


def test_forms_ai_picked_the_same_are_not_merged():
    first = _ask(user_words="one for no. 3", recipient_ai_understood=3)
    second = _ask(user_words="one more for no. 3", recipient_ai_understood=3)

    assert len(_finalize(first, second).slots) == 2


def test_the_count_is_compared_after_merging():
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the email to no. 3",
        "emphasis_user_requested": ["firmware"],
    }

    plan = _finalize(AM_EMAIL, again, _added(), count_user_requested=2)

    assert [s.user_words for s in plan.slots] == [
        "email no. 3 and stress MOQ 300; also mention firmware in the email to no. 3",
        "",
    ]


def test_duplicates_are_merged_before_the_limit_cuts():
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the email to no. 3",
        "emphasis_user_requested": ["firmware"],
    }

    plan = _finalize(*_five_asks()[:4], again)

    assert len(plan.slots) == 4
    assert not any("per round" in note for note in plan.notes)


def test_same_person_different_forms_are_two_drafts():
    note = _ask(
        user_words="a note for them as well", recipient_ai_understood=3, form_user_requested="linkedin_note"
    )

    assert len(_finalize(AM_EMAIL, note).slots) == 2


def test_what_he_said_about_language_and_tone_wins():
    plan = _finalize(AM_EMAIL, language_user_requested="Spanish", tone_user_requested="more relaxed")

    assert (plan.language, plan.tone, plan.notes) == ("Spanish", "more relaxed", ())


def test_round_lines_for_two_drafts():
    assert messages.round_lines(_finalize(AM_EMAIL, NOAH_NOTE), NEW_FERN, KNOWLEDGE) == [
        f"Draft 1: email, sent to annemarie@newfern-inc.com → {AM_LINE}",
        "  Emphasis (yours): MOQ 300",
        "  Selling points (my pick): low minimum order (MOQ)",
        "  Opening cites: post by Anne-Marie Dubois (Founder & CEO @ New Fern Technologies) on 2026-09-20, "
        "first-person",
        "  Why: the founder says they need a factory for 1,000 units, so I open with that post",
        f"Draft 2: LinkedIn connection note → {NOAH_LINE}",
        "  Selling points (my pick): the categories we specialise in",
        "  Opening cites no post",
        f"  {NOAH_LINE}; writing to them anyway",
        "Language: English",
        "Tone: short and professional, no sales pitch",
        "Notes:",
        "- No language given; using the default, English",
        "- No tone given; using the default: short and professional, no sales pitch",
    ]


def test_round_lines_show_what_ai_decides_and_what_cannot_be_done():
    ask = _ask(user_words="one for no. 3", recipient_ai_understood=3, form_ai_planned="linkedin_message")

    lines = messages.round_lines(_finalize(ask, unsupported=["just send it for me"]), NEW_FERN, KNOWLEDGE)

    assert lines[:2] == [
        f"Draft 1: LinkedIn message (format chosen by me) → {AM_LINE}",
        '  You said: "one for no. 3"',
    ]
    assert (
        "Cannot do: just send it for me (drafts are written, not sent; you copy and send them yourself)"
        in lines
    )


def test_round_lines_for_a_draft_added_by_ai():
    plan = _finalize(AM_EMAIL, NOAH_NOTE, _added(opening_ai_planned=2733), count_user_requested=3)

    lines = messages.round_lines(plan, NEW_FERN, KNOWLEDGE)

    assert f"Draft 3 (added by me): article → {COMPANY_LINE}" in lines
    assert "  Opening cites: post by Noah R. (Producer) on 2026-09-21, third-party" in lines
    assert not any(line.startswith("  You said") for line in lines)


def test_round_lines_for_an_article():
    ask = _ask(
        user_words="write an article about small batches",
        form_user_requested="article",
        emphasis_user_requested=["small batches"],
    )

    lines = messages.round_lines(_finalize(ask), NEW_FERN, KNOWLEDGE)

    assert lines[:2] == [f"Draft 1: article → {COMPANY_LINE}", "  Emphasis (yours): small batches"]


def test_plan_text_heads_and_ends_the_plan():
    said = messages.plan_text(
        {"plan": plan_to_state(_finalize(AM_EMAIL)), "lead": NEW_FERN, "knowledge": KNOWLEDGE, "drafts": {}}
    )
    nothing = messages.plan_text(
        {"plan": plan_to_state(_finalize(_added())), "lead": NEW_FERN, "knowledge": KNOWLEDGE, "drafts": {}}
    )

    assert said.startswith("OK, 1 for New Fern Technologies:\nDraft 1: email")
    assert nothing.startswith(
        "You did not say what to write, so I planned these 1:\nDraft 1 (added by me): article → "
        f"{COMPANY_LINE}"
    )
    assert said.endswith(
        '\n\nTo change something just say so, for example "send draft 2 to no. 3", "make draft 1 a LinkedIn '
        'message" or "add an article". '
        'Reply "go ahead" when it looks right, or "never mind" to stop.'
    )


def test_render_ended_for_a_cancel():
    assert messages.render_ended({"decision": "cancel"}) == {"text": messages.CANCELLED_TEXT}


def test_render_ended_refuses_an_unknown_decision():
    with pytest.raises(ValueError, match="only cancel / done are valid"):
        messages.render_ended({"decision": "approve"})


def test_person_line_without_a_position():
    assert person_line(NOAH) == NOAH_LINE


def test_the_plan_shortens_a_long_headline():
    long_role = "Getting things done in Japan: Fintech | GTM | Strategy | Partnerships | Innovation"
    evidence = KNOWLEDGE["evidence"][0] | {"role": long_role}
    very_long = evidence | {"role": "ceo @ Trailpup - GPS collars for curious dogs and more words"}

    assert evidence_line(evidence, short=True) == (
        "post by Noah R. (Getting things done in Japan: Fintech) on 2026-09-21, third-party"
    )
    shortened = evidence_line(very_long, short=True)
    assert shortened.startswith("post by Noah R. (ceo @ Trailpup - GPS collars for curious…)")
    assert long_role in evidence_line(evidence)


def test_the_plan_round_trips_through_state():
    plan = _finalize(AM_EMAIL, MIKE, _added(), count_user_requested=3, unsupported=["just send it for me"])

    assert plan_from_state(plan_to_state(plan)) == plan


def test_the_plan_in_state_is_plain_json():
    plan = plan_to_state(_finalize(AM_EMAIL, NOAH_NOTE))

    assert json.loads(json.dumps(plan)) == plan


def test_every_slot_remembers_where_it_came_from():
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the email to no. 3",
        "emphasis_user_requested": ["firmware"],
    }

    plan = _finalize(AM_EMAIL, NOAH_NOTE, again, _added(), count_user_requested=3)

    assert [(s.number, s.sources) for s in plan.slots] == [(1, (0, 2)), (2, (1,)), (3, (3,))]


def test_previous_drafts_are_numbered_as_the_user_saw_them():
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the email to no. 3",
        "emphasis_user_requested": ["firmware"],
    }
    ai_plan = _ai_plan(AM_EMAIL, NOAH_NOTE, again, _added())
    plan = plan_to_state(finalize_plan(ai_plan, NEW_FERN, CONFIG, previous={}, drafts={}).plan)

    previous = previous_drafts(ai_plan, plan)

    assert [d["plan_number"] for d in previous] == [1, 2, 1, None]
    assert previous[1] == {**NOAH_NOTE, "plan_number": 2}
    assert previous_drafts({}, {}) == []


def test_the_revision_block_is_only_there_when_revising():
    ai_plan = _ai_plan(AM_EMAIL, NOAH_NOTE)
    previous = previous_drafts(
        ai_plan, plan_to_state(finalize_plan(ai_plan, NEW_FERN, CONFIG, previous={}, drafts={}).plan)
    )

    first = build_messages(LINES, NEW_FERN, KNOWLEDGE, feedback="", previous=[], drafts={}, plan={})
    revising = build_messages(
        LINES,
        NEW_FERN,
        KNOWLEDGE,
        feedback="make draft 2 a LinkedIn message",
        previous=previous,
        drafts={},
        plan={"slots": []},
    )

    assert len(first) == 4 and len(revising) == 5
    block = revising[3]["content"]
    assert block.startswith("This round revises the previous plan.")
    assert "What the user said:\nmake draft 2 a LinkedIn message" in block
    assert "Draft 2 as the user saw it is your previous [1]:" in block
    assert '  [1] {"user_words": "and a connection note for Noah"' in block
    assert '"plan_number"' not in block
    assert revising[4]["content"] == "\n".join(LINES)


def test_untouched_changes_flags_a_slot_nobody_asked_to_change():
    ai_plan = _ai_plan(AM_EMAIL, NOAH_NOTE)
    previous = previous_drafts(
        ai_plan, plan_to_state(finalize_plan(ai_plan, NEW_FERN, CONFIG, previous={}, drafts={}).plan)
    )
    changed_both = _ai_plan(
        AM_EMAIL | {"form_user_requested": "linkedin_message"},
        NOAH_NOTE | {"form_user_requested": "linkedin_message"},
    )
    only_second = _ai_plan(AM_EMAIL, NOAH_NOTE | {"form_user_requested": "linkedin_message"})

    assert untouched_changes(previous, changed_both, "make draft 2 a LinkedIn message", {}) == [
        "draft 1 was not named by the user, yet its item is not returned unchanged (email no. 3 and stress "
        "MOQ 300)"
    ]
    assert untouched_changes(previous, only_second, "第二份改成私信", {}) == []
    assert untouched_changes([], only_second, "", {}) == []
    dropped_first = {"1": new_entry() | {"status": "dropped"}}
    assert (
        untouched_changes(previous, _ai_plan(NOAH_NOTE), "Add one more: one more article", dropped_first)
        == []
    )


def test_a_revision_keeps_what_ai_added_before():
    said_nothing = finalize_plan(
        _ai_plan(_added(form_ai_planned="email"), _added()), NEW_FERN, CONFIG, previous={}, drafts={}
    )
    previous = plan_to_state(said_nothing.plan)
    drafts = drafts_after_plan({}, said_nothing)
    first = _ask(
        plan_number=1,
        user_words="make draft 1 a LinkedIn message",
        form_user_requested="linkedin_message",
        form_ai_planned="",
    )
    ai_plan = _ai_plan(first, _added(plan_number=2))

    revised = finalize_plan(ai_plan, NEW_FERN, CONFIG, previous=previous, drafts=drafts).plan
    fresh = finalize_plan(
        _ai_plan(first | {"plan_number": 0}, _added()), NEW_FERN, CONFIG, previous={}, drafts={}
    ).plan

    assert [(s.number, s.form, s.sources) for s in revised.slots] == [
        (1, "linkedin_message", (0,)),
        (2, "article", (1,)),
    ]
    assert len(fresh.slots) == 1


def test_the_revision_block_groups_by_what_the_user_saw():
    previous = [
        AM_EMAIL | {"plan_number": 1},
        NOAH_NOTE | {"plan_number": 2},
        AM_EMAIL | {"user_words": "also mention firmware in the email to no. 3", "plan_number": 1},
        _added() | {"plan_number": None},
    ]

    lines = _revision_text("make draft 2 a LinkedIn message", previous, {}, {"slots": []}).split("\n")

    assert lines[4] == (
        "Draft 1 as the user saw it was merged from your previous [0] and [2] "
        "(same recipient, same format and same address, so the program merged them):"
    )
    assert lines[5].startswith('  [0] {"user_words": "email no. 3 and stress MOQ 300"')
    assert lines[6].startswith('  [2] {"user_words": "also mention firmware in the email to no. 3"')
    assert lines[7] == "Draft 2 as the user saw it is your previous [1]:"
    assert lines[9] == (
        "Not in the plan (extra items the program did not take, or items cut by the per-round limit); "
        "the user never saw these:"
    )
    assert lines[10].startswith('  [3] {"user_words": ""')
    assert lines[lines.index("What the user said:") + 1] == "make draft 2 a LinkedIn message"


def test_a_revised_form_on_the_wrong_half_is_moved_back():
    lines = LINES + ["User: make draft 1 a LinkedIn message"]
    payload = _ai_plan(AM_EMAIL | {"form_ai_planned": "linkedin_message"})

    revised = _parse(payload, lines=lines, revising=True).drafts[0]
    fresh = _parse(payload, lines=lines, revising=False).drafts[0]

    assert (revised.form_user_requested, revised.form_ai_planned) == ("linkedin_message", "")
    assert (fresh.form_user_requested, fresh.form_ai_planned) == ("email", "linkedin_message")


COMPANY_EMAIL = _ask(
    user_words="an email to the website address",
    recipient_user_requested="the website",
    recipient_ai_understood=1,
    form_user_requested="email",
    form_ai_planned="",
)
SMALL_BATCH_ARTICLE = _ask(
    user_words="an article about small batches",
    form_user_requested="article",
    form_ai_planned="",
    emphasis_user_requested=["small batches"],
)


def _first_round(*drafts: dict) -> tuple[dict, dict]:
    fin = finalize_plan(_ai_plan(*drafts), NEW_FERN, CONFIG, previous={}, drafts={})
    return plan_to_state(fin.plan), drafts_after_plan({}, fin)


def _revise(previous: dict, drafts: dict, *items: dict, **overrides) -> tuple[Finalized, dict]:
    fin = finalize_plan(_ai_plan(*items, **overrides), NEW_FERN, CONFIG, previous=previous, drafts=drafts)
    return fin, drafts_after_plan(drafts, fin)


def _as(draft: dict, number: int) -> dict:
    return draft | {"plan_number": number}


def _ledger(drafts: dict, **statuses: str) -> dict:
    out = {k: dict(v) for k, v in drafts.items()}
    for key, status in statuses.items():
        out[key].update(status=status, version=1, plan_version=1, text=f"text of draft {key}")
    return out


def test_the_first_plan_numbers_from_one_and_opens_the_ledger():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)

    assert [(s["number"], s["plan_version"]) for s in plan["slots"]] == [(1, 1), (2, 1)]
    assert {k: (e["status"], e["version"], e["slot"]["number"]) for k, e in drafts.items()} == {
        "1": ("planned", 0, 1),
        "2": ("planned", 0, 2),
    }


def test_a_dropped_number_is_never_given_out_again():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE, COMPANY_EMAIL)

    fin, after = _revise(plan, drafts, _as(AM_EMAIL, 1), _as(COMPANY_EMAIL, 3), SMALL_BATCH_ARTICLE)

    assert [s.number for s in fin.plan.slots] == [1, 3, 4]
    assert fin.dropped == (2,)
    assert after["2"]["status"] == "dropped"
    assert (after["4"]["status"], after["4"]["version"], after["4"]["slot"]["form"]) == (
        "planned",
        0,
        "article",
    )
    assert after["2"]["slot"]["form"] == "linkedin_note"

    fin2, _after2 = _revise(
        plan_to_state(fin.plan),
        after,
        _as(AM_EMAIL, 1),
        _as(COMPANY_EMAIL, 3),
        _as(SMALL_BATCH_ARTICLE, 4),
        NOAH_NOTE,
    )
    assert [s.number for s in fin2.plan.slots] == [1, 3, 4, 5]


def test_an_approved_draft_stays_exactly_as_it_was():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    drafts = _ledger(drafts, **{"1": "approved", "2": "written"})

    fin, after = _revise(
        plan, drafts, _as(AM_EMAIL | {"form_user_requested": "linkedin_message"}, 1), _as(NOAH_NOTE, 2)
    )

    first = fin.plan.slots[0]
    assert (first.number, first.form, first.plan_version, first.sources) == (1, "email", 1, (0,))
    assert after["1"] == drafts["1"]


def test_plan_version_moves_only_for_the_slot_that_changed():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    drafts = _ledger(drafts, **{"1": "written", "2": "replan"})

    fin, after = _revise(
        plan, drafts, _as(AM_EMAIL, 1), _as(NOAH_NOTE | {"form_user_requested": "linkedin_message"}, 2)
    )

    assert [(s.number, s.plan_version) for s in fin.plan.slots] == [(1, 1), (2, 2)]
    assert (after["1"]["status"], after["2"]["status"]) == ("written", "planned")


def test_a_language_change_moves_every_slot_but_the_approved_one():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE, COMPANY_EMAIL)
    drafts = _ledger(drafts, **{"1": "approved", "2": "written", "3": "written"})

    fin, after = _revise(
        plan,
        drafts,
        _as(AM_EMAIL, 1),
        _as(NOAH_NOTE, 2),
        _as(COMPANY_EMAIL, 3),
        language_user_requested="Spanish",
    )

    assert [s.plan_version for s in fin.plan.slots] == [1, 2, 2]
    assert [after[k]["status"] for k in ("1", "2", "3")] == ["approved", "planned", "planned"]


def test_the_limit_counts_live_drafts_including_approved_ones():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE, COMPANY_EMAIL, SMALL_BATCH_ARTICLE)
    drafts = _ledger(drafts, **{"1": "approved", "2": "dropped", "3": "written", "4": "written"})
    noah_message = NOAH_NOTE | {
        "user_words": "and a LinkedIn message for Noah",
        "form_user_requested": "linkedin_message",
    }
    singalo = _ask(
        user_words="a note for no. 4 as well", recipient_ai_understood=4, form_user_requested="linkedin_note"
    )
    plan["slots"] = [s for s in plan["slots"] if s["number"] != 2]

    fin, _after = _revise(
        plan,
        drafts,
        _as(AM_EMAIL, 1),
        _as(COMPANY_EMAIL, 3),
        _as(SMALL_BATCH_ARTICLE, 4),
        noah_message,
        singalo,
    )

    assert [s.number for s in fin.plan.slots] == [1, 3, 4, 5]
    assert fin.plan.slots[-1].form == "linkedin_message"
    assert (
        "At most 4 drafts per round (final ones count); 1 new one(s) were not added. Drop a draft first to "
        "add more" in fin.plan.notes
    )


def test_a_new_draft_same_as_an_old_one_merges_into_the_old_number():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    again = AM_EMAIL | {
        "user_words": "also mention firmware in the one to no. 3",
        "emphasis_user_requested": ["firmware"],
    }

    fin, after = _revise(plan, drafts, _as(AM_EMAIL, 1), _as(NOAH_NOTE, 2), again)

    assert [s.number for s in fin.plan.slots] == [1, 2]
    assert fin.plan.slots[0].emphasis == ("MOQ 300", "firmware")
    assert fin.plan.slots[0].plan_version == 2
    assert set(after) == {"1", "2"}


def test_two_old_drafts_made_the_same_drop_the_later_number():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    same_as_first = AM_EMAIL | {"user_words": "and a connection note for Noah"}

    fin, after = _revise(plan, drafts, _as(AM_EMAIL, 1), _as(same_as_first, 2))

    assert [s.number for s in fin.plan.slots] == [1]
    assert fin.dropped == (2,)
    assert after["2"]["status"] == "dropped"
    assert "Draft 2 and draft 1 are the same email to Anne-Marie Dubois; merged into one" in fin.plan.notes


def test_nothing_said_stays_nothing_said_while_revising():
    plan, drafts = _first_round(_added(form_ai_planned="email"), _added())

    fin, _after = _revise(plan, drafts, _as(_added(form_ai_planned="email"), 1), _as(_added(), 2))

    assert fin.plan.ai_plans_all is True
    assert [s.number for s in fin.plan.slots] == [1, 2]


def test_the_ledger_after_a_new_plan():
    base = _finalize(AM_EMAIL).slots[0]
    slots = (
        replace(base, number=1, plan_version=2),
        replace(base, number=2, plan_version=1),
        replace(base, number=3, plan_version=1),
        replace(base, number=4, plan_version=1),
        replace(base, number=5, plan_version=1),
    )
    plan = replace(_finalize(AM_EMAIL), slots=slots)
    drafts = _ledger(
        {str(n): new_entry() for n in range(1, 6)},
        **{"1": "written", "2": "rewrite", "3": "replan", "4": "replan", "5": "approved"},
    )
    drafts["2"]["feedback"] = "shorter"
    drafts["3"]["feedback"] = "more casual"

    after = drafts_after_plan(drafts, Finalized(plan=plan, dropped=()))

    assert [after[k]["status"] for k in ("1", "2", "3", "4", "5")] == [
        "planned",
        "rewrite",
        "rewrite",
        "planned",
        "approved",
    ]
    assert after["2"]["feedback"] == "shorter"
    assert drafts["1"]["status"] == "written"


def test_the_revision_block_marks_each_slot_by_its_status():
    previous = [
        AM_EMAIL | {"plan_number": 1},
        NOAH_NOTE | {"plan_number": 2},
        COMPANY_EMAIL | {"plan_number": 3},
    ]
    drafts = _ledger(
        {str(n): new_entry() for n in range(1, 5)},
        **{"1": "approved", "2": "rewrite", "3": "replan", "4": "dropped"},
    )
    drafts["4"]["slot"] = plan_to_state(_finalize(SMALL_BATCH_ARTICLE))["slots"][0]

    text = _revision_text("Draft 3: make it a LinkedIn message", previous, drafts, {"slots": []})

    assert "Draft 1 as the user saw it (final, cannot change, return unchanged) is your previous [0]:" in text
    assert (
        "Draft 2 as the user saw it (the user only wants the text changed; return the plan unchanged) is "
        "your previous [1]:" in text
    )
    assert (
        "Draft 3 as the user saw it (the user wants this draft's plan changed) is your previous [2]:" in text
    )
    assert (
        "Already dropped: draft 4 (article → the company itself (no. 1); emphasis small batches; selling "
        "points moq; opening cites no post). "
        "Do not return these numbers unless the user asks for one back. "
        "If they do, return one item with that plan_number, filled in as its original plan plus whatever "
        "they want changed"
    ) in text
    assert (
        "an item continuing draft N above gets N (if that draft was merged from several items, all of them "
        "get N); a new item gets 0." in text
    )


def test_parse_only_takes_numbers_from_the_last_plan():
    lines = LINES + ["User: drop draft 2"]
    payload = _ai_plan(AM_EMAIL | {"plan_number": 2})

    with pytest.raises(AiPlanCallFailed, match="the previous plan only has \\[1\\]"):
        parse_ai_plan(payload, lines, NEW_FERN, KNOWLEDGE, revising=True, numbers={1})
    assert (
        parse_ai_plan(payload, lines, NEW_FERN, KNOWLEDGE, revising=True, numbers={1, 2})
        .drafts[0]
        .plan_number
        == 2
    )
    assert parse_ai_plan(payload, lines, NEW_FERN, KNOWLEDGE, revising=False).drafts[0].plan_number == 0
    with pytest.raises(AiPlanCallFailed, match="plan_number is -1"):
        parse_ai_plan(_ai_plan(AM_EMAIL | {"plan_number": -1}), lines, NEW_FERN, KNOWLEDGE, revising=True)


def test_read_plan_takes_the_numbers_from_the_previous_plan():
    previous = [AM_EMAIL | {"plan_number": 1}]
    answer = json.dumps(_ai_plan(AM_EMAIL | {"plan_number": 2}), ensure_ascii=False)

    with pytest.raises(AiPlanCallFailed, match="the previous plan only has"):
        read_ai_plan(
            _FakeClient(answer),
            LINES,
            NEW_FERN,
            KNOWLEDGE,
            feedback="make draft 1 a LinkedIn message",
            previous=previous,
            drafts={"1": new_entry()},
            plan={"slots": [{"number": 1}]},
            config=CONFIG,
        )


def test_a_dropped_draft_comes_back_with_its_number_while_revising():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE, COMPANY_EMAIL)
    fin, drafts = _revise(plan, drafts, _as(AM_EMAIL, 1), _as(COMPANY_EMAIL, 3))
    assert drafts["2"]["status"] == "dropped"

    back, after = _revise(
        plan_to_state(fin.plan), drafts, _as(AM_EMAIL, 1), _as(NOAH_NOTE, 2), _as(COMPANY_EMAIL, 3)
    )

    assert [(s.number, s.plan_version) for s in back.plan.slots] == [(1, 1), (2, 1), (3, 1)]
    assert after["2"]["status"] == "planned"


def test_a_slot_without_its_old_items_is_shown_by_its_plan():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    previous = [AM_EMAIL | {"plan_number": 1}]
    plan["slots"][1]["sources"] = []

    text = _revision_text("make draft 1 a LinkedIn message", previous, drafts, plan)

    assert (
        "Draft 2 as the user saw it has no matching item in your previous drafts. Its current plan is: "
        "LinkedIn connection note → Noah R.; selling points categories; opening cites no post. "
        "Return one item that follows this plan, with plan_number 2"
    ) in text


def test_read_plan_lets_a_dropped_number_come_back():
    plan, drafts = _first_round(AM_EMAIL, NOAH_NOTE)
    fin, drafts = _revise(plan, drafts, _as(AM_EMAIL, 1))
    previous = [AM_EMAIL | {"plan_number": 1}]
    answer = json.dumps(
        _ai_plan(AM_EMAIL | {"plan_number": 1}, NOAH_NOTE | {"plan_number": 2}), ensure_ascii=False
    )

    got = read_ai_plan(
        _FakeClient(answer),
        LINES + ["User: and a connection note for Noah"],
        NEW_FERN,
        KNOWLEDGE,
        feedback="keep draft 2 after all",
        previous=previous,
        drafts=drafts,
        plan=plan_to_state(fin.plan),
        config=CONFIG,
    )

    assert [d.plan_number for d in got.drafts] == [1, 2]
