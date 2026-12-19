-- Feedback remembers the run whose card was clicked.

alter table lead_feedback
    add column run_id bigint references runs (id) on delete cascade;

create index lead_feedback_run_idx on lead_feedback (run_id);
