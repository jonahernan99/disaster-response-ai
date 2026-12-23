-- A star schema for reporting (module 4, Data Warehousing), built from the normalized store.
--
-- Design notes
-- * Grain of fact_event: one row per reported event, as in the source table. event_id stays
--   as a degenerate dimension, so every fact can be traced back to its source row.
-- * Dimensions use surrogate keys. The load upserts on the natural key, so a key never
--   changes between loads and a report built on the exported tables keeps working.
-- * Unknown members instead of nulls: an event without a recorded end date points to date
--   key -1, an event without a department to the place of its country. Every foreign key in
--   the fact table is not null, so an inner join never drops a fact.
-- * Measures stay null when the source did not record them. A count of 0 and a missing
--   count are different things, and sums in SQL and in Power BI skip nulls.
-- * Names are unqualified: the command line puts the tables in a schema of their own
--   ("warehouse") through the search path; the tests use a throw-away schema.

create table if not exists dim_date (
    date_key integer primary key,  -- yyyymmdd; -1 = not recorded
    full_date date unique,
    year smallint,
    quarter smallint,
    month smallint,
    month_name text,
    day smallint,
    iso_week smallint,
    day_of_week smallint,  -- 1 = Monday
    day_name text,
    is_weekend boolean,
    colombia_season text
        constraint dim_date_season_known check (colombia_season in ('rainy', 'dry')),
    oni numeric(4, 2),  -- NOAA Oceanic Niño Index of the month; null before 1950
    enso_phase text
        constraint dim_date_enso_known check (enso_phase in ('el_nino', 'la_nina', 'neutral')),
    constraint dim_date_unknown_is_empty check ((date_key = -1) = (full_date is null))
);

create table if not exists dim_hazard (
    hazard_key integer generated always as identity primary key,
    hazard text not null unique,
    hazard_group text not null
);

create table if not exists dim_place (
    place_key integer generated always as identity primary key,
    level text not null
        constraint dim_place_level_known check (level in ('country', 'admin1', 'admin2')),
    country_code char(2) not null,
    country_name text not null,
    admin1_code text,
    admin1_name text,
    admin2_code text,
    admin2_name text,
    natural_region text,  -- Colombian natural region of the department; null elsewhere
    latitude double precision,  -- municipality centre, when known
    longitude double precision,
    constraint dim_place_natural_key unique nulls not distinct
        (country_code, admin1_code, admin2_code),
    constraint dim_place_level_matches check (
        (level = 'country') = (admin1_code is null)
        and (level = 'admin2') = (admin2_code is not null)
    )
);

create table if not exists dim_source (
    source_key integer generated always as identity primary key,
    dataset_id text not null unique,
    country_code char(2) not null,
    source text not null,
    licence text not null,
    url text not null
);

create table if not exists enso_month (
    year smallint not null,
    month smallint not null,
    oni numeric(4, 2) not null,
    phase text not null,
    primary key (year, month)
);

create table if not exists fact_event (
    event_id text primary key,
    start_date_key integer not null
        constraint fact_event_start_date_known references dim_date,
    end_date_key integer not null
        constraint fact_event_end_date_known references dim_date,
    hazard_key integer not null
        constraint fact_event_hazard_known references dim_hazard,
    place_key integer not null
        constraint fact_event_place_known references dim_place,
    source_key integer not null
        constraint fact_event_source_known references dim_source,
    location_method text not null,
    event_count smallint not null default 1,
    duration_days integer,  -- end minus start, plus one; null without an end date
    deaths integer,
    injured integer,
    missing integer,
    people_affected integer,
    families_affected integer,
    evacuated integer,
    homes_destroyed integer,
    homes_damaged integer,
    total_cost numeric(16, 2),
    cost_currency char(3),
    is_severe boolean  -- 100 or more people affected; null when not recorded
);

create index if not exists fact_event_start_date_idx on fact_event (start_date_key);
create index if not exists fact_event_hazard_idx on fact_event (hazard_key);
create index if not exists fact_event_place_idx on fact_event (place_key);
