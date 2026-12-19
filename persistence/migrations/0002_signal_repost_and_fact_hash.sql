-- fact_key becomes fact_hash, and a signal keeps the post it reposts (id, text, author,
-- headline, url) so a repost is stored as two quotable texts.

alter table signals rename column fact_key to fact_hash;
alter index signals_fact_key_idx rename to signals_fact_hash_idx;

alter table signals
    add column reposted_external_id   text,
    add column reposted_text          text,
    add column reposted_actor_name    text,
    add column reposted_actor_headline text,
    add column reposted_actor_url     text;

alter table signals
    add constraint signals_repost_all_or_nothing check (
        (reposted_external_id is null and reposted_text is null)
        or (reposted_external_id is not null and reposted_text is not null)
    );
