-- Contact lookup: company profiles, people looked up, the contacts found, and the
-- per-actor spend that the monthly cap is checked against.

create table company_profiles (
    id bigserial primary key,
    lead_id bigint not null references leads (id) on delete cascade,
    run_id  bigint references runs (id) on delete set null,

    website              text,
    employee_count       int check (employee_count >= 0),
    employee_count_range text,
    founded_year         int check (founded_year between 1800 and 2100),
    location             text,
    industries           text[],
    phone                text,

    raw        jsonb not null,
    fetched_at timestamptz not null
);

create index company_profiles_lead_idx on company_profiles (lead_id, fetched_at desc);

create table person_lookups (
    id bigserial primary key,
    lead_id   bigint not null references leads (id) on delete cascade,
    signal_id bigint references signals (id) on delete set null,
    run_id    bigint references runs (id) on delete set null,

    person_linkedin_url text not null,
    person_name         text,
    headline            text,

    current_company_name         text,
    current_company_linkedin_url text,
    matches_lead                 boolean not null,

    raw        jsonb not null,
    fetched_at timestamptz not null,

    unique (lead_id, person_linkedin_url)
);

create table lead_contacts (
    id bigserial primary key,
    lead_id bigint not null references leads (id) on delete cascade,
    run_id  bigint references runs (id) on delete set null,
    person_lookup_id bigint references person_lookups (id) on delete cascade,

    channel    text not null check (channel in ('email', 'phone')),
    value      text not null check (value <> ''),
    source     text not null check (source in ('website', 'linkedin_email_search')),
    source_url text,

    email_status    text,
    catch_all       boolean,
    found_in_google boolean,
    quality_score   int check (quality_score between 0 and 100),

    found_at timestamptz not null,

    constraint lead_contacts_email_search_has_person
        check (source <> 'linkedin_email_search' or person_lookup_id is not null)
);

create unique index lead_contacts_dedup_idx
    on lead_contacts (lead_id, channel, lower(value), source);

create table actor_spend (
    id bigserial primary key,
    run_id  bigint references runs (id) on delete set null,
    lead_id bigint references leads (id) on delete set null,

    actor      text not null,
    purpose    text not null check (purpose in ('company_profile', 'person_email')),
    item_count int not null check (item_count >= 0),
    cost_usd   numeric(10, 5) not null check (cost_usd >= 0),

    called_at timestamptz not null
);

create index actor_spend_called_at_idx on actor_spend (called_at);
