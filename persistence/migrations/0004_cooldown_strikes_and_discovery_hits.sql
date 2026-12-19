-- A strike counter for the cooldown, and one row per (query, lead, run) hit for query statistics.

alter table leads
    add column cooldown_strikes int not null default 0
        check (cooldown_strikes >= 0);

create table lead_discovery_hits (
    id       bigserial primary key,
    query_id bigint not null references queries (id),
    lead_id  bigint not null references leads (id) on delete cascade,
    run_id   bigint not null references runs (id) on delete cascade,

    novel boolean not null,

    created_at timestamptz not null default now(),

    unique (query_id, lead_id, run_id)
);

create index lead_discovery_hits_lead_idx on lead_discovery_hits (lead_id);
