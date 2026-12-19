from __future__ import annotations

import random
from dataclasses import replace

import pytest

from delivery.cards import (
    ACTION_APPROVE,
    ACTION_REJECT,
    ACTION_SKIP,
    BAND_COLORS,
    COMPANY_MARK,
    OUTER_RULE,
    SUMMARY_COLOR,
    SUMMARY_MARK,
    CardConfig,
    choose,
    lead_message,
    load_card_config,
    summary_message,
)
from models import (
    NO_CONTACTS,
    CardContacts,
    CardEmail,
    CardEvidence,
    CardPerson,
    CardQuote,
    CardRelation,
    CompanyProfile,
    ContactSource,
    LeadCard,
)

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


def _card(score: int, lead_id: int = 0, name: str = "") -> LeadCard:
    return LeadCard(
        lead_id=lead_id or score,
        display_name=name or f"Company {lead_id or score}",
        score=score,
        icp_fit=8,
        signal_strength=8,
        seniority=8,
        moq_fit=8,
        recency=6,
        reachability=2,
        corroboration=3,
        analysis="They just finished crowdfunding and are looking for a manufacturer.",
        evidence=(
            CardEvidence(
                author="Menon",
                role="Founder",
                when="2026-08-19",
                url="https://www.linkedin.com/posts/aaa",
                quotes=(
                    CardQuote(
                        text="We just wrapped our Kickstarter",
                        meaning="The founder says this in person, and it is about this company.",
                    ),
                ),
            ),
        ),
        unplaced_quotes=(),
        unpaired_means="",
        contacts=NO_CONTACTS,
    )


def test_the_real_config_file_loads():
    config = load_card_config()
    assert config.a_score > config.qualified_score > config.review_score
    assert config.a_quota >= 1
    assert config.b_quota >= 1
    assert sum(config.weights.values()) == 100
    assert set(config.weights) == set(WEIGHTS)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"a_score": 60}, "band B would always be empty"),
        ({"review_score": 60}, "would overlap the pushed band"),
        ({"a_quota": 0}, "quotas must be at least 1"),
    ],
)
def test_broken_thresholds_blow_up_at_load_time(tmp_path, bad, match):
    import yaml

    raw = {
        "qualified_score": 60,
        "review_score": 40,
        "delivery": {
            "a_score": 75,
            "a_quota": 5,
            "b_quota": 10,
            "review_sample_size": 5,
            "push_below_line": False,
        },
    }
    raw.update({k: v for k, v in bad.items() if k in raw})
    raw["delivery"].update({k: v for k, v in bad.items() if k not in raw})

    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    (tmp_path / "scoring.yaml").write_text(
        yaml.safe_dump({"weights": {"llm": {"icp_fit": 100}, "det": {}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=match):
        load_card_config(path)


def test_bands_split_on_score():
    digest = choose(
        [_card(80), _card(76), _card(70), _card(60), _card(59), _card(40), _card(39)],
        config=CONFIG,
        rng=random.Random(0),
    )
    assert [c.score for c in digest.a] == [80, 76]
    assert [c.score for c in digest.b] == [70, 60]
    assert digest.review_total == 2
    assert {c.score for c in digest.review_samples} == {59, 40}


def test_the_quota_cuts_the_lowest_scores_and_says_so():
    cards = [_card(60 + i, lead_id=i) for i in range(14)]
    digest = choose(cards, config=CONFIG, rng=random.Random(0))

    assert len(digest.b) == CONFIG.b_quota
    assert digest.held_back_b == 4
    assert min(c.score for c in digest.b) > max(c.score for c in cards if c not in digest.b)

    summary = summary_message(digest, run_id=27, company_count=20, origin=None)
    tally = str(summary["attachments"][0]["blocks"])
    assert "*Held back by quota*" in tally and "4" in tally


def test_ties_break_on_lead_id_so_truncation_is_stable():
    cards = [_card(65, lead_id=i) for i in (7, 3, 9, 1)]
    config = CardConfig(**{**CONFIG.__dict__, "b_quota": 2})

    first = choose(cards, config=config, rng=random.Random(0))
    second = choose(list(reversed(cards)), config=config, rng=random.Random(0))
    assert [c.lead_id for c in first.b] == [1, 3]
    assert [c.lead_id for c in second.b] == [1, 3]


def test_the_review_sample_is_reproducible_for_a_given_seed():
    cards = [_card(40 + i, lead_id=i) for i in range(19)]
    a = choose(cards, config=CONFIG, rng=random.Random(42))
    b = choose(cards, config=CONFIG, rng=random.Random(42))
    c = choose(cards, config=CONFIG, rng=random.Random(7))

    assert [x.lead_id for x in a.review_samples] == [x.lead_id for x in b.review_samples]
    assert len(a.review_samples) == CONFIG.review_sample_size
    assert [x.lead_id for x in a.review_samples] != [x.lead_id for x in c.review_samples]
    assert [x.score for x in a.review_samples] == sorted((x.score for x in a.review_samples), reverse=True)


def test_a_day_with_nothing_over_the_line_still_gets_a_message():
    digest = choose([_card(30), _card(20)], config=CONFIG, rng=random.Random(0))
    assert digest.pushed_count == 0

    summary = summary_message(digest, run_id=27, company_count=15, origin=None)
    text = str(summary)
    assert "No lead in this run cleared the line" in text
    assert "not a fault" in text
    blocks = summary["attachments"][0]["blocks"]
    assert summary["attachments"][0]["color"] == SUMMARY_COLOR
    assert blocks[0]["text"]["text"] == f"{SUMMARY_MARK} Lead report"
    assert blocks[1]["text"]["text"] == "Run 27"


def test_a_lead_shows_seven_dimensions_quotes_and_three_buttons():
    message = lead_message(_card(80, lead_id=1281, name="Tagwise Inc."), band="A", run_id=27, weights=WEIGHTS)
    attachment = message["attachments"][0]
    blocks = attachment["blocks"]
    text = str(blocks)

    assert attachment["color"] == BAND_COLORS["A"]
    assert BAND_COLORS["A"] != BAND_COLORS["B"]
    assert SUMMARY_COLOR not in BAND_COLORS.values()

    assert blocks[0]["text"]["text"] == OUTER_RULE
    assert blocks[-1]["text"]["text"] == OUTER_RULE
    assert any(b["type"] == "divider" for b in blocks)

    assert blocks[1] == {
        "type": "header",
        "text": {"type": "plain_text", "text": f"{COMPANY_MARK} Tagwise Inc."},
    }
    assert "80 / 100" in blocks[2]["text"]["text"]
    assert "8 / 10" in blocks[3]["fields"][1]["text"]

    detail = blocks[3]
    assert detail["text"]["text"] == ":bar_chart: *Score breakdown*"
    assert len(detail["fields"]) == 2
    assert len(detail["fields"][0]["text"].splitlines()) == 7
    assert len(detail["fields"][1]["text"].splitlines()) == 7
    assert all(len(b.get("fields", [])) <= 10 for b in blocks)

    assert "*Is it a device we build?*  (weight 25)" in text
    assert "*How recent is it?*  (weight 10)" in text
    assert "*Do independent signals agree?*" in text

    sections = [b["text"]["text"] for b in blocks if b["type"] == "section" and "text" in b]
    assert any(t.startswith(":brain: *Score analysis*") for t in sections)
    assert any(t.startswith(":mag: *Post evidence*") for t in sections)

    group = next(t for t in sections if t.startswith("*1.*") and "Author" in t)
    assert group.splitlines() == [
        "*1.*",
        "Author: Menon",
        "Author headline: Founder",
        "Posted: 2026-08-19",
        "Post link: <https://www.linkedin.com/posts/aaa>",
        "What it shows: The founder says this in person, and it is about this company.",
        "Quote:",
        "> We just wrapped our Kickstarter",
    ]

    assert attachment["fallback"] == "Band A score 80 Tagwise Inc."
    assert "text" not in message

    actions = [b for b in blocks if b["type"] == "actions"]
    assert len(actions) == 1
    assert actions[0]["block_id"] == "lead:1281:run:27"
    assert [e["action_id"] for e in actions[0]["elements"]] == [
        ACTION_APPROVE,
        ACTION_SKIP,
        ACTION_REJECT,
    ]
    values = {e["value"] for e in actions[0]["elements"]}
    assert values == {'{"lead_id":1281,"run_id":27}'}
    assert "query_id" not in "".join(values)


def test_a_lead_without_quotes_or_links_still_renders():
    bare = LeadCard(
        **{
            **_card(80).__dict__,
            "evidence": (),
            "unplaced_quotes": (),
            "unpaired_means": "",
            "analysis": "",
        }
    )
    blocks = lead_message(bare, band="A", run_id=27, weights=WEIGHTS)["attachments"][0]["blocks"]
    assert any(b["type"] == "actions" for b in blocks)
    assert not any("Post evidence" in str(b) for b in blocks)
    assert not any("Score analysis" in str(b) for b in blocks)


def test_means_that_do_not_pair_are_shown_once_and_unplaced_quotes_last():
    base = _card(80)
    card = LeadCard(
        **{
            **base.__dict__,
            "evidence": (replace(base.evidence[0], quotes=(CardQuote("q1", None), CardQuote("q2", None))),),
            "unplaced_quotes": (CardQuote("q3", None),),
            "unpaired_means": "Together the three quotes show they just finished crowdfunding.",
        }
    )
    sections = _texts(lead_message(card, band="A", run_id=27, weights=WEIGHTS))

    assert (
        ":mag: *Post evidence*\nWhat it shows (overall): Together the three quotes show they just finished "
        "crowdfunding." in sections
    )
    group = next(t for t in sections if t.startswith("*1.*") and "Author" in t)
    assert "Quote 1:\n> q1\nQuote 2:\n> q2" in group
    assert "What it shows" not in group
    assert any(t.startswith("*Other quotes*") and "> q3" in t for t in sections)


def test_the_baseline_area_shows_only_the_verdict_line():
    long_analysis = "\n".join(
        [
            "Category: Kova Trackers makes tracking devices, pet trackers in particular.",
            "Event: the trackers had quality problems during the campaign.",
            "Seniority: nobody from Kova Trackers is speaking.",
            "Volume: no quantity is mentioned.",
            "Verdict: worth watching, do not contact yet.",
        ]
    )
    card = LeadCard(**{**_card(52, lead_id=9, name="Kova Trackers").__dict__, "analysis": long_analysis})
    digest = choose([card], config=CONFIG, rng=random.Random(0))
    text = str(summary_message(digest, run_id=27, company_count=1, origin=None)["attachments"][0]["blocks"])

    assert "Verdict: worth watching, do not contact yet." in text
    assert "Category: Kova Trackers" not in text
    assert "Seniority:" not in text


def test_a_free_form_analysis_falls_back_to_the_first_line():
    card = LeadCard(
        **{
            **_card(52, lead_id=9).__dict__,
            "analysis": "This company makes trackers and just finished crowdfunding.",
        }
    )
    digest = choose([card], config=CONFIG, rng=random.Random(0))
    text = str(summary_message(digest, run_id=27, company_count=1, origin=None)["attachments"][0]["blocks"])
    assert "This company makes trackers and just finished crowdfunding." in text


def test_a_failed_harvest_does_not_claim_the_empty_result_is_fine():
    digest = choose([], config=CONFIG, rng=random.Random(0))

    ok = str(summary_message(digest, run_id=27, company_count=0, origin=None)["attachments"][0]["blocks"])
    assert "That is a valid result, not a fault" in ok
    assert "Every harvest in this run failed" not in ok

    bad = str(
        summary_message(digest, run_id=27, company_count=0, origin=None, failed=True)["attachments"][0][
            "blocks"
        ]
    )
    assert "Every harvest in this run failed" in bad
    assert "That is a valid result, not a fault" not in bad
    assert "Lead report" in bad


def test_a_conversation_run_says_where_it_came_from():
    digest = choose([_card(80, 1)], config=CONFIG, rng=random.Random(0))

    with_origin = str(summary_message(digest, run_id=31, company_count=1, origin="https://x/root"))
    assert "<https://x/root|this conversation>" in with_origin

    without = str(summary_message(digest, run_id=31, company_count=1, origin=None))
    assert "this conversation" not in without


def test_push_below_line_puts_everything_under_the_line_in_band_c():
    config = CardConfig(**{**CONFIG.__dict__, "push_below_line": True})
    digest = choose(
        [_card(80), _card(70), _card(59), _card(40), _card(39), _card(5)],
        config=config,
        rng=random.Random(0),
    )
    assert [c.score for c in digest.a] == [80]
    assert [c.score for c in digest.b] == [70]
    assert [c.score for c in digest.c] == [59, 40, 39, 5]
    assert digest.review_samples == ()
    assert digest.review_total == 2
    assert (digest.pushed_count, digest.qualified_count) == (6, 2)


def test_switch_off_leaves_band_c_empty():
    digest = choose([_card(80), _card(30)], config=CONFIG, rng=random.Random(0))
    assert digest.c == ()


def test_a_band_c_card_is_grey_and_says_it_missed_the_line():
    message = lead_message(_card(45), band="C", run_id=27, weights=WEIGHTS)
    attachment = message["attachments"][0]
    assert attachment["color"] == BAND_COLORS["C"]
    assert "Band C · below the line" in str(attachment["blocks"][2])
    assert attachment["fallback"].startswith("Band C · below the line score 45")
    actions = next(b for b in attachment["blocks"] if b["type"] == "actions")
    assert [e["action_id"] for e in actions["elements"]] == [ACTION_APPROVE, ACTION_SKIP, ACTION_REJECT]


def test_summary_with_only_band_c_says_none_passed_but_cards_follow():
    config = CardConfig(**{**CONFIG.__dict__, "push_below_line": True})
    digest = choose([_card(45), _card(20)], config=config, rng=random.Random(0))
    text = str(summary_message(digest, run_id=27, company_count=2, origin=None))
    assert "The cards below are all below it" in text
    assert "not a fault" not in text
    assert "C below the line 2" in text


def _with_contacts(contacts):
    return LeadCard(**{**_card(74, lead_id=1388, name="Trailpup").__dict__, "contacts": contacts})


def _texts(message):
    return [b["text"]["text"] for b in message["attachments"][0]["blocks"] if b.get("text")]


def test_the_contact_and_profile_sections_for_trailpup():
    contacts = CardContacts(
        website_url="https://trailpup.com",
        company_page_url="https://www.linkedin.com/company/trailpup/",
        profile=CompanyProfile(
            "http://www.trailpup.com", 11, "2-10", 2022, "United States", ("Music",), None, {}
        ),
        emails=(
            CardEmail(
                "sam@trailpup.com",
                ContactSource.LINKEDIN_EMAIL_SEARCH,
                "https://www.linkedin.com/in/sam-hadley-a1b2c3d4",
                "sam hadley",
                "risky",
                True,
                True,
                75,
                None,
            ),
            CardEmail(
                "contact@trailpup.com",
                ContactSource.WEBSITE,
                "https://home.trailpup.com",
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        ),
        people=(
            CardPerson(
                "sam hadley",
                CardRelation.MEMBER,
                "Founder",
                None,
                "https://www.linkedin.com/in/sam-hadley-a1b2c3d4",
                "https://www.linkedin.com/posts/x",
            ),
        ),
    )
    message = lead_message(_with_contacts(contacts), band="B", run_id=45, weights=WEIGHTS)
    texts = _texts(message)

    titles = [t.splitlines()[0] for t in texts]
    assert (
        titles.index(":information_source: *Company profile*")
        == titles.index(":bar_chart: *Score breakdown*") + 1
    )
    profile = next(t for t in texts if t.startswith(":information_source:"))
    assert profile.splitlines()[1:] == [
        "Headcount: 11 (self-reported size band 2-10)",
        "Founded: 2022",
        "Headquarters: United States",
        "Industry: Music",
    ]

    emails = next(t for t in texts if t.startswith("*Email*"))
    assert emails.splitlines() == [
        "*Email*",
        "*1.*",
        "Address: sam@trailpup.com",
        "Source: sam hadley's LinkedIn profile (<https://www.linkedin.com/in/sam-hadley-a1b2c3d4>)",
        "Deliverability: delivery not certain (provider says risky)",
        "Can it be verified upfront: no. The domain accepts mail for any address and never bounces, so "
        "nothing confirms this mailbox is in use",
        "Seen in public: appears in Google search results",
        "Quality score: 75 / 100 (scored by the email provider)",
        "*2.*",
        "Address: contact@trailpup.com",
        "Source: company homepage (<https://home.trailpup.com>)",
        "Reliability: published on the company website, not verified separately",
    ]
    assert next(t for t in texts if t.startswith("*Web*")).splitlines() == [
        "*Web*",
        "Website: <https://trailpup.com>",
        "LinkedIn company page: <https://www.linkedin.com/company/trailpup/>",
    ]
    assert next(t for t in texts if t.startswith("*People*")).splitlines() == [
        "*People*",
        "*1.*",
        "Name: sam hadley",
        "Relation to this company: works at this company",
        "Position: Founder",
        "LinkedIn profile: <https://www.linkedin.com/in/sam-hadley-a1b2c3d4>",
        "Related post: <https://www.linkedin.com/posts/x>",
    ]


def test_nothing_found_yet_still_shows_the_email_group_and_no_profile():
    texts = _texts(lead_message(_with_contacts(NO_CONTACTS), band="B", run_id=45, weights=WEIGHTS))
    assert "*Email*\nNone found yet" in texts
    assert not any(t.startswith(("*Web*", "*People*", ":information_source:")) for t in texts)


def test_names_with_ampersands_are_escaped_for_slack():
    person = CardPerson(
        "Harbor&Pine",
        CardRelation.OWN_PAGE,
        None,
        None,
        "https://www.linkedin.com/company/harbor&pine/posts",
        None,
    )
    contacts = CardContacts(
        website_url=None, company_page_url=None, profile=None, emails=(), people=(person,)
    )
    texts = _texts(lead_message(_with_contacts(contacts), band="B", run_id=45, weights=WEIGHTS))
    people = next(t for t in texts if t.startswith("*People*"))
    assert "Name: Harbor&amp;Pine" in people
    assert "Relation to this company: posted from this company's own page" in people
    assert "LinkedIn company page: <https://www.linkedin.com/company/harbor&pine/posts>" in people
    assert "LinkedIn profile" not in people


def test_a_valid_email_is_translated_not_printed_raw():
    email = CardEmail(
        value="martin@widgetherd.com",
        source=ContactSource.LINKEDIN_EMAIL_SEARCH,
        source_url="https://www.linkedin.com/in/martin-hale42",
        person_name="Martin Hale",
        email_status="valid",
        catch_all=False,
        found_in_google=False,
        quality_score=80,
        other_company=None,
    )
    contacts = CardContacts(website_url=None, company_page_url=None, profile=None, emails=(email,), people=())
    texts = _texts(lead_message(_with_contacts(contacts), band="B", run_id=45, weights=WEIGHTS))
    emails = next(t for t in texts if t.startswith("*Email*"))
    assert "Deliverability: deliverable, verified by the provider (provider says valid)" in emails
    assert "Note:" not in emails


def test_an_email_from_his_other_job_says_whose_it_is():
    email = CardEmail(
        value="owen.park@rawgraincreative.com",
        source=ContactSource.LINKEDIN_EMAIL_SEARCH,
        source_url="https://www.linkedin.com/in/owenpark",
        person_name="Owen Park",
        email_status="risky",
        catch_all=True,
        found_in_google=False,
        quality_score=60,
        other_company="Rawgrain",
    )
    contacts = CardContacts(website_url=None, company_page_url=None, profile=None, emails=(email,), people=())
    texts = _texts(lead_message(_with_contacts(contacts), band="B", run_id=46, weights=WEIGHTS))
    lines = next(t for t in texts if t.startswith("*Email*")).splitlines()
    assert lines[:5] == [
        "*Email*",
        "*1.*",
        "Address: owen.park@rawgraincreative.com",
        "Source: Owen Park's LinkedIn profile (<https://www.linkedin.com/in/owenpark>)",
        "Note: this is their address at Rawgrain, not at this company",
    ]


def test_an_analysis_written_on_one_line_is_split_into_one_item_per_line():
    card = replace(
        _card(15),
        analysis=(
            "Category: Clausewell Legal does not make tracking or air-quality devices. Event: no evidence "
            "at all."
            "Seniority: the speaker is a co-founder of the company. Volume: no evidence. Verdict: not worth "
            "contacting."
        ),
    )
    texts = _texts(lead_message(card, band="B", run_id=46, weights=WEIGHTS))
    analysis = next(t for t in texts if t.startswith(":brain:"))
    assert analysis.splitlines() == [
        ":brain: *Score analysis*",
        "Category: Clausewell Legal does not make tracking or air-quality devices.",
        "Event: no evidence at all.",
        "Seniority: the speaker is a co-founder of the company.",
        "Volume: no evidence.",
        "Verdict: not worth contacting.",
    ]
