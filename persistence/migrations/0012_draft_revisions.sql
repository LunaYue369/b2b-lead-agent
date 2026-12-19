-- Every version of every outreach draft, with the plan it was written from.

create table draft_revisions (
    id             bigserial primary key,
    thread_id      text        not null,
    lead_id        bigint      not null references leads (id) on delete cascade,
    reply_index    int         not null,
    slot_number    int         not null,
    draft_version  int         not null check (draft_version >= 1),
    plan_version   int         not null check (plan_version >= 1),
    plan_slot      jsonb       not null,
    form           text        not null,
    recipient_name text,
    address        text,
    text           text        not null,
    verdict        text        not null
        check (verdict in ('approved', 'rewrite', 'replan', 'dropped', 'cancelled')),
    feedback       text        not null default '',
    user_reply     text        not null,
    created_at     timestamptz not null default now(),
    unique (thread_id, reply_index, slot_number)
);

create index draft_revisions_lead_idx on draft_revisions (lead_id);
