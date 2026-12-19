-- Drafts left waiting too long can be marked abandoned.

alter table draft_revisions drop constraint draft_revisions_verdict_check;
alter table draft_revisions add constraint draft_revisions_verdict_check
    check (verdict in ('approved', 'rewrite', 'replan', 'dropped', 'cancelled', 'abandoned'));
