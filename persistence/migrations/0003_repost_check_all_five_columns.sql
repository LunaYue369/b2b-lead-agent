-- The repost columns are either all set or all null.

alter table signals drop constraint signals_repost_all_or_nothing;

alter table signals
    add constraint signals_repost_all_or_nothing check (
        (
            reposted_external_id is null
            and reposted_text is null
            and reposted_actor_name is null
            and reposted_actor_headline is null
            and reposted_actor_url is null
        )
        or (reposted_external_id is not null and reposted_text is not null)
    );
