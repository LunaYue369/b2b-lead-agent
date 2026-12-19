-- Query filters (author keywords and the like) become part of a query's identity.

alter table queries
    add column filters jsonb not null default '{}';

alter table queries
    add constraint queries_filters_is_object
    check (jsonb_typeof(filters) = 'object');

create unique index queries_identity_key on queries (text_normalized, filters);

alter table queries
    drop constraint queries_text_normalized_key;
