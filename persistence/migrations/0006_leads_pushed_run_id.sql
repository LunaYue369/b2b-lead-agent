-- Leads remember the run that pushed their card, so a card is not sent twice.

alter table leads
    add column pushed_run_id bigint references runs (id) on delete set null;
