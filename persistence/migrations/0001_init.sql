-- Initial schema: runs, queries and their executions, raw signals, leads with their
-- evidence, human feedback, and memories.

create table runs (
    id          bigserial primary key,
    run_type    text        not null check (run_type in ('scheduled', 'interactive')),
    status      text        not null check (status in ('running', 'completed', 'failed', 'partial')),
    run_date    date        not null,
    started_at  timestamptz not null default now(),
    finished_at timestamptz,
    error       text
);

create index runs_run_date_idx on runs (run_date desc);

create table queries (
    id        bigserial primary key,
    text      text not null,

    text_normalized text not null unique,

    source_type text not null check (source_type in ('linkedin_post')),
    source      text not null check (source in ('manual', 'interactive', 'memory_generated')),

    generated_by_memory_key text,

    pool text not null check (pool in ('pinned', 'proven', 'candidate')),

    cadence_days int not null check (cadence_days >= 1),

    is_active  boolean     not null default true,
    last_run_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),

    constraint queries_memory_key_required
        check (source <> 'memory_generated' or generated_by_memory_key is not null)
);

create index queries_pickable_idx on queries (pool, is_active, last_run_at);

create table query_executions (
    id       bigserial primary key,
    run_id   bigint not null references runs (id) on delete cascade,
    query_id bigint not null references queries (id),

    status      text not null check (status in ('running', 'completed', 'failed')),
    started_at  timestamptz not null default now(),
    finished_at timestamptz,
    error       text,

    raw_result_count  int not null default 0,

    billed_item_count int not null default 0,

    signal_dropped_count    int not null default 0,
    candidate_dropped_count int not null default 0,

    drop_reasons jsonb not null default '{}'::jsonb,

    unique_company_count    int not null default 0,
    researchable_lead_count int not null default 0,
    cooldown_skipped_count  int not null default 0,
    excluded_skipped_count  int not null default 0,
    novel_lead_count        int not null default 0,
    qualified_lead_count    int not null default 0,

    constraint query_executions_triage_adds_up check (
        status <> 'completed'
        or researchable_lead_count + cooldown_skipped_count + excluded_skipped_count
           = unique_company_count
    ),
    constraint query_executions_qualified_within_researchable
        check (qualified_lead_count <= researchable_lead_count),
    constraint query_executions_novel_within_unique
        check (novel_lead_count <= unique_company_count)
);

create index query_executions_query_idx on query_executions (query_id, started_at desc);
create index query_executions_run_idx on query_executions (run_id);

create table signals (
    id     bigserial primary key,
    run_id bigint references runs (id) on delete set null,

    source      text not null,
    source_type text not null check (source_type in ('linkedin_post')),
    external_id text not null unique,
    url         text not null,

    text text not null,
    content_hash text not null,
    fact_key text not null,

    query_search  text not null,
    matched_terms text[] not null default '{}',

    actor_name     text not null,
    actor_headline text not null,
    actor_url      text not null,
    actor_type     text not null check (actor_type in ('profile', 'company')),

    event_at    timestamptz not null,
    observed_at timestamptz not null,
    created_at  timestamptz not null default now()
);

create index signals_seen_window_idx on signals (created_at desc, content_hash);
create index signals_fact_key_idx on signals (fact_key);

create table leads (
    id bigserial primary key,

    identity_kind  text not null check (identity_kind in ('li_id', 'li_slug', 'domain', 'name')),
    identity_value text not null,

    linkedin_company_id text,
    linkedin_slug       text,
    domain              text,
    normalized_name     text not null,
    display_name        text not null,

    status text not null default 'new'
        check (status in ('new', 'pushed', 'in_draft', 'excluded')),

    cooldown_until timestamptz,

    score int check (score between 0 and 100),

    llm_icp_fit int check (llm_icp_fit between 0 and 10),

    llm_signal_strength int check (llm_signal_strength between 0 and 10),

    llm_seniority int check (llm_seniority between 0 and 10),

    llm_moq_fit int check (llm_moq_fit between 0 and 10),

    llm_analysis text,

    det_recency int check (det_recency between 0 and 10),

    det_reachability int check (det_reachability between 0 and 10),

    det_corroboration int check (det_corroboration between 0 and 10),

    first_seen_run_id bigint references runs (id) on delete set null,
    last_analyzed_at  timestamptz,
    pushed_at         timestamptz,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now(),

    unique (identity_kind, identity_value),

    constraint leads_excluded_has_no_cooldown
        check (status <> 'excluded' or cooldown_until is null)
);

create index leads_cooldown_idx on leads (status, cooldown_until);
create unique index leads_linkedin_company_id_idx
    on leads (linkedin_company_id) where linkedin_company_id is not null;
create unique index leads_linkedin_slug_idx
    on leads (linkedin_slug) where linkedin_slug is not null;
create unique index leads_domain_idx on leads (domain) where domain is not null;
create index leads_normalized_name_idx on leads (normalized_name);

create table lead_evidence (
    id           bigserial primary key,
    lead_id      bigint not null references leads (id) on delete cascade,
    signal_id    bigint not null references signals (id) on delete cascade,
    content_hash text   not null,
    lead_type text not null check (
        lead_type in ('author', 'headline', 'mentioned',
                      'repost_author', 'repost_headline', 'repost_mentioned')
    ),
    created_at timestamptz not null default now(),

    unique (lead_id, content_hash)
);

create index lead_evidence_signal_idx on lead_evidence (signal_id);

create table lead_feedback (
    id      bigserial primary key,
    lead_id bigint not null references leads (id) on delete cascade,

    feedback_type text not null
        check (feedback_type in ('approve', 'skip', 'reject', 'ignored')),

    note text,

    author text not null,

    created_at timestamptz not null default now()
);

create index lead_feedback_lead_idx on lead_feedback (lead_id, created_at desc);

create table memories (
    id bigserial primary key,

    scope text not null check (scope in ('query', 'lead')),

    key text not null unique,

    statement text not null,

    confidence numeric(4, 3) not null check (confidence between 0 and 1),

    support jsonb not null,

    status text not null default 'active' check (status in ('active', 'retired')),

    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index memories_active_idx on memories (scope, status, confidence desc);

alter table queries
    add constraint queries_generated_by_memory_fk
    foreign key (generated_by_memory_key) references memories (key);
