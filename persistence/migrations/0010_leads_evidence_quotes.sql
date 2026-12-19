-- The verbatim quotes of an assessment, and what each one means, are stored on the lead.

alter table leads
    add column llm_evidence_quotes  text[],
    add column llm_evidence_means   text,
    add column last_analyzed_run_id bigint references runs (id) on delete set null;

alter table leads
    add constraint leads_evidence_quotes_not_empty
    check (llm_evidence_quotes is null or cardinality(llm_evidence_quotes) >= 1);
