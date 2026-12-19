-- Queries carry the topics they were drafted for, used to retrieve past results by topic.

alter table queries
    add column topics text[] not null default '{}';
