-- Live alerts from global feeds (USGS earthquakes, GDACS), module 2 part 2.
--
-- A feed re-sends the same alert many times, revised (magnitude, alert level, end date) and
-- not always in order. Each alert is one row keyed by (source, source_id); the source's own
-- modification time is its version, and only a strictly newer version replaces a row.
-- Replaced versions are kept in live_alert_version by a trigger, and every ingestion run is
-- logged in ingest_run. Needs schema.sql first (hazard, admin2).

create table if not exists live_alert (
    source text not null constraint live_alert_source_known check (source in ('usgs', 'gdacs')),
    source_id text not null,
    hazard text not null constraint live_alert_hazard_known references hazard,
    title text not null,
    event_time timestamptz not null,
    end_time timestamptz,
    modified timestamptz not null,
    severity numeric,
    severity_unit text,
    alert_level text constraint live_alert_level_known
        check (alert_level in ('green', 'yellow', 'orange', 'red')),
    country text,
    geom geography(Point, 4326) not null,
    url text,
    aliases text[] not null default '{}',
    revisions integer not null default 1,
    first_seen timestamptz not null default now(),
    primary key (source, source_id),
    constraint live_alert_times_ordered check (end_time is null or end_time >= event_time)
);

create index if not exists live_alert_geom_idx on live_alert using gist (geom);
create index if not exists live_alert_event_time_idx on live_alert (event_time);
-- Nearest-municipality searches (KNN with <->) on DIVIPOLA centres.
create index if not exists admin2_centre_idx on admin2 using gist (centre);

create table if not exists live_alert_version (
    source text not null,
    source_id text not null,
    modified timestamptz not null,
    severity numeric,
    alert_level text,
    end_time timestamptz,
    replaced_at timestamptz not null default now(),
    primary key (source, source_id, modified),
    foreign key (source, source_id) references live_alert on delete cascade
);

create or replace function live_alert_keep_version() returns trigger
language plpgsql as $$
begin
    insert into live_alert_version (source, source_id, modified, severity, alert_level, end_time)
    values (old.source, old.source_id, old.modified, old.severity, old.alert_level, old.end_time)
    on conflict do nothing;
    return new;
end;
$$;

create or replace trigger live_alert_versioned
    before update of modified on live_alert
    for each row when (old.modified is distinct from new.modified)
    execute function live_alert_keep_version();

create table if not exists ingest_run (
    run_id bigint generated always as identity primary key,
    source text not null,
    started_at timestamptz not null,
    finished_at timestamptz not null default now(),
    fetched integer not null,
    inserted integer not null,
    updated integer not null,
    unchanged integer not null,
    stale integer not null,
    merged integer not null,
    constraint ingest_run_counts_add_up
        check (inserted + updated + unchanged + stale = fetched)
);
