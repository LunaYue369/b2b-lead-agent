-- Runs started from a conversation carry its thread id.

alter table runs
    add column thread_id text;

create index runs_thread_id_idx on runs (thread_id) where thread_id is not null;
