# B2B Lead Discovery Agent

[Case study](https://lunayue369.github.io/projects/b2b-lead-agent.html) · [Portfolio](https://lunayue369.github.io)

**A lead discovery agent for B2B hardware sales.** It finds companies that are about to need a manufacturer, before they start asking for quotes: it harvests public LinkedIn posts, filters them with rules, scores each company with an LLM whose quotes are verified against the source text, looks up who to contact, posts ranked lead cards to Slack, and drafts the outreach in a follow-up conversation. Built on LangGraph with human-in-the-loop interrupts, PostgreSQL and Slack.

> Portfolio version of a system I built and ran in production for a B2B hardware manufacturer. The code and the test suite are the real ones. The seller ("Acme Devices"), its product domain (GPS trackers and indoor air-quality monitors), every company and person in the tests, and all values in `config/` are invented. See [Sample data](#sample-data).

## Why this exists

A contract manufacturer wins a project months before the purchase order. By the time a startup posts "looking for a factory", five suppliers are already in its inbox. The useful moment is earlier: a crowdfunding campaign that just closed, a founder hiring their first hardware engineer, a prototype shown at a trade show.

Those moments are public, but finding them by hand does not scale. Keyword search on LinkedIn returns mostly noise: suppliers advertising themselves, recruiters, buying guides, the same press release reposted by twenty accounts. A salesperson can spend an hour a day reading posts and find one company worth writing to.

Handing the whole feed to an LLM fails differently. It is expensive, it happily scores a competitor's advert as a hot lead, and it invents the sentence that "proves" the company is buying.

This project splits the work. Rules that cost nothing throw out what can be recognised without judgement. The model judges only what is left, must quote the post verbatim, and code checks every quote. Anything computable (how recent, how reachable, how many independent signals) is computed, not asked. A person makes the final call with one click.

## What it does

- **Runs a daily discovery batch.** Picks today's queries from three pools (pinned, proven, candidate) within a daily budget, ranked by a Wilson lower bound on their past yield so that a query with three lucky runs does not outrank one with fifty steady ones.
- **Filters before spending.** Two rule gates in plain code: one drops whole posts (off-topic terms, buying guides, text already seen under another account), the other drops a single company candidate (suppliers, media, crowdfunding platforms) while keeping the other companies named in the same post.
- **Resolves who the post is about.** One post can point to the author's employer, to companies it mentions, or to the original author of a repost. Candidates are merged into one cluster per company by an identity ladder: LinkedIn id, slug, domain, then normalised name.
- **Scores each company on seven dimensions.** Four are judged by the model (category fit, signal strength, seniority of the speaker, order-size fit) and three are computed by code (recency, reachability, corroboration). The model's quotes are located in the source text; an answer with a quote that is not there is sent back, and only for the companies that failed.
- **Does not pay twice.** Each analysed company gets a cooldown that depends on its score, so a company that was a poor fit yesterday is not analysed again today.
- **Finds a way to reach them.** Classifies every post author's relation to the company (nine cases, from "works there" to "only mentioned it"), pays for a profile lookup only where it can change the answer, and reads the company homepage for addresses on the company's own domain.
- **Posts lead cards to Slack.** Score breakdown, the verbatim evidence, people and addresses with a plain statement of how much each can be trusted, and three buttons: Contact, Not this time, Do not contact.
- **Searches on request.** Mention the agent in Slack with what you are looking for. It asks a question if the request is too vague, drafts search queries, shows the plan with a cost estimate, and waits for "run". A monthly cap stops a run before any money is spent.
- **Drafts the outreach.** In a card's thread the agent asks what to write (email, LinkedIn message, connection note, or an article), proposes a plan, writes the drafts, and revises them one by one as you comment, until each is final or dropped.

## How it works

Two entry points share one pipeline.

```mermaid
flowchart LR
    T1[Daily timer] --> S[Select queries - code]
    T2[Slack conversation] --> P[Plan queries - LLM, screened by code]
    S --> H[Harvest posts]
    P --> H
    H --> F1[Post-level gate - rules]
    F1 --> N[Expand to companies, merge by identity]
    N --> F2[Company-level gate - rules]
    F2 --> C{In cooldown?}
    C -- yes --> X[Skip]
    C -- no --> A[Score - LLM 4 dims + code 3 dims]
    A --> V[Verify quotes against source]
    V --> DB[(Postgres)]
    DB --> K[Find contacts]
    K --> SL[Lead cards in Slack]
    SL --> B[Buttons: contact / skip / reject]
```

The two conversations are LangGraph state graphs checkpointed in Postgres. Each pauses at interrupts while it waits for a person and resumes when the reply arrives, hours or days later, in the same Slack thread.

```mermaid
flowchart TD
    subgraph Lead search
    U[understand_intent] -- too vague --> Q((ask)) --> U
    U --> R[retrieve_knowledge] --> PQ[plan_queries] --> G((await go))
    G --> CR[classify_reply]
    CR -- change --> U
    CR -- run --> RH[run_harvest] --> FC[find_contacts] --> D[deliver]
    end
    subgraph Drafting
    RK[retrieve_knowledge] --> AR((ask what to write)) --> PD[plan_drafts]
    PD --> AP((await plan)) --> CP[classify_plan_reply]
    CP -- revise --> PD
    CP -- approve --> WD[write_draft] --> AW((await feedback))
    AW --> CF[classify_feedback] --> RR[record_round]
    RR -- replan --> PD
    RR -- rewrite --> WD
    RR -- wait --> AW
    end
```

| Job | Done by | How it is kept honest |
|---|---|---|
| Which queries run today | Code | Pools, budget and a ranking computed from past executions |
| Drop noise | Code | Rule lists in `config/filters.yaml`; drop reasons are counted per query execution |
| Is this company a buyer | LLM | Must quote the post; code locates each quote in the source text and re-asks on a miss |
| Recency, reachability, corroboration | Code | Lookup tables in `config/scoring.yaml`, so every score points at a row |
| Draft search queries | LLM | Code rejects unsupported syntax, banned terms and over-long queries before anything runs |
| What a reply means (run, change, cancel) | LLM | Strict JSON schema; a failed call fails the turn and the user's next message retries it |
| Outreach text | LLM | Code checks numbers against the fact sheet, the greeting, the length limit and first-person claims; fails are rewritten |

## Design decisions

- **Rules first, model second.** A buying guide written by a factory reads like a strong lead to a model. A term list catches it for free, so the model never sees it.
- **Two kinds of drop.** Dropping a post and dropping one company named in a post are separate types. Treating a company page's post as "drop the whole item" once discarded the customers that page was announcing.
- **The model fills only what needs judgement.** Dates, link counts and thresholds are code. The same input always gives the same three numbers.
- **Quotes are verified.** Evidence shown on a card is the verbatim span found in the stored post, not the model's retelling.
- **Vendor behind an interface.** Only `adapters/` knows the scraping vendor's field names. A recorded dataset can be replayed through the same interface at no cost.
- **Raw data is kept.** Every harvest is stored as returned, so rules and prompts can be re-run against history.
- **Layer rules are enforced.** `scripts/check_isolation.py` fails if the core imports Slack, a vendor or the database driver, or if `models/` imports anything outside the standard library.
- **Money is counted where it is spent.** Every paid call records its real charge; the monthly cap is checked against that ledger plus the quote for the next run.
- **State is never changed in place.** Graph nodes return new values, because an in-place change does not reach the checkpoint.

## Sample data

Real prospects, real posts and a real seller's facts do not belong in a public repository, so this version runs in an invented domain.

- **The seller, "Acme Devices"**, with a fact sheet in `config/facts.json`: minimum order, categories, services, certifications. The drafting step may only state what is in this file.
- **Rule lists, scoring tables and seed queries** in `config/`, rewritten for GPS trackers and air-quality monitors. The numbers are placeholders.
- **Fictional prospects** throughout the tests (Trailpup, Tagwise, New Fern Technologies and others), with hand-written fixtures under `tests/fixtures/` in the shape the vendor returns.

Nothing in `config/` has been tuned against live results in this domain.

## Repository layout

```
models/              shared types, standard library only
adapters/            Apify actors (posts, company, profile) and homepage fetch
discovery/           the pipeline: normalise, gates, scoring, cooldown, authorship
query_intelligence/  query statistics, daily selection, planner knowledge
persistence/         Postgres: 13 migrations, one module per table group
delivery/            Slack cards, buttons, conversation routing, sending
triggers/            entry points: daily run, Slack process, the two graphs
config/              YAML and JSON: rules, scoring, budgets, seller facts
scripts/             migrate, seed queries, layer check, graph walkthrough
tests/               1,030 tests
```

About 15,300 lines of application code and 15,700 lines of tests.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
python scripts/check_isolation.py
```

All 1,030 tests run offline in under a minute. Model calls, Apify, Slack and the database are replaced by fakes; no key is needed.

## Running it

Needs Python 3.12, a Postgres database, an OpenAI key, an Apify token and a Slack app created from `delivery/slack_app_manifest.yaml`. Copy `.env.example` to `.env`, then:

```bash
python -m scripts.migrate --apply          # create the tables
python -m scripts.seed_queries --apply     # load config/queries.yaml
python -m triggers.scheduled_discovery --plan-only   # show today's queries, spend nothing
python -m triggers.scheduled_discovery     # the daily run
python -m triggers.slack_buttons           # the Slack process: buttons and conversations
```

`python -m scripts.try_interactive` walks the lead-search graph with stubbed models, without a database or any cost.

## Notes on language

The production system talked to a Chinese-speaking sales team. For this public version the prompts, the agent's messages and the configuration are in English. The English prompts have not been tuned against a live model. Time expressions in a search request are parsed in both English and Chinese.

## Tech stack

- **Agent orchestration**: LangGraph (two state graphs, conditional routing, human-in-the-loop interrupts, Postgres checkpointing)
- **LLM**: OpenAI API with structured outputs (JSON Schema), output validation with targeted retry
- **Data**: PostgreSQL (psycopg 3), SQL migrations, YAML-driven rules
- **Integrations**: Slack (Bolt, Socket Mode, Block Kit), Apify actors for LinkedIn data
- **Testing**: pytest, 1,030 offline tests; ruff
