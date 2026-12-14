-- Disaster events in PostgreSQL + PostGIS (module 2).
--
-- Design notes
-- * Reference tables hold every name once: country, dataset, hazard, admin1 (department or
--   province) and admin2 (municipality). An event stores only codes.
-- * hazard_group depends on hazard alone, so it lives in hazard, not in event (3NF).
-- * event.country_code is implied by event.dataset_id. It is kept because the admin
--   foreign keys need it, and the composite foreign key to dataset (dataset_id,
--   country_code) makes a mismatch impossible.
-- * Every rule has a name, so a failed load says which rule a row broke. The loader checks
--   the same rules before inserting (disasterai.db.load.RULES) to report every bad row at
--   once instead of only the first.
-- * Secondary indexes are in indexes.sql, so the benchmark can measure queries without them.

create extension if not exists postgis;

create table if not exists country (
    country_code char(2) primary key,
    name text not null unique
);

create table if not exists dataset (
    dataset_id text primary key,
    country_code char(2) not null references country,
    source text not null,
    licence text not null,
    url text not null,
    unique (dataset_id, country_code)
);

create table if not exists hazard (
    hazard text primary key,
    hazard_group text not null
        constraint hazard_group_known
        check (hazard_group in ('natural', 'technological', 'conflict', 'other'))
);

create table if not exists admin1 (
    country_code char(2) not null references country,
    admin1_code text not null,
    name text not null,
    primary key (country_code, admin1_code)
);

create table if not exists admin2 (
    country_code char(2) not null,
    admin2_code text not null,
    admin1_code text not null,
    name text not null,
    centre geography(Point, 4326),
    primary key (country_code, admin2_code),
    unique (country_code, admin1_code, admin2_code),
    foreign key (country_code, admin1_code) references admin1,
    -- DIVIPOLA codes start with their department's code.
    constraint admin2_inside_admin1 check (left(admin2_code, length(admin1_code)) = admin1_code)
);

create table if not exists event (
    event_id text primary key,
    dataset_id text not null,
    country_code char(2) not null,
    start_date date not null,
    end_date date,
    raw_type text not null,
    hazard text not null,
    admin1_code text,
    admin2_code text,
    place text,
    location_method text not null,
    geom geography(Point, 4326),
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
    description text,
    constraint event_dataset_known foreign key (dataset_id, country_code)
        references dataset (dataset_id, country_code),
    constraint event_hazard_known foreign key (hazard) references hazard,
    constraint event_admin1_known foreign key (country_code, admin1_code) references admin1,
    -- The municipality must exist and belong to the event's department.
    constraint event_admin2_known foreign key (country_code, admin1_code, admin2_code)
        references admin2 (country_code, admin1_code, admin2_code),
    constraint event_dates_ordered check (end_date is null or end_date >= start_date),
    constraint event_counts_not_negative check (
        coalesce(deaths, 0) >= 0 and coalesce(injured, 0) >= 0 and coalesce(missing, 0) >= 0
        and coalesce(people_affected, 0) >= 0 and coalesce(families_affected, 0) >= 0
        and coalesce(evacuated, 0) >= 0 and coalesce(homes_destroyed, 0) >= 0
        and coalesce(homes_damaged, 0) >= 0 and coalesce(total_cost, 0) >= 0
    ),
    constraint event_cost_has_currency check ((total_cost is null) = (cost_currency is null)),
    constraint event_location_method_known check (location_method in (
        'code', 'name', 'department', 'point', 'polygon_mean', 'outside_canada', 'none'
    )),
    -- Methods that place an event on the map must give a point; the others must not.
    constraint event_geom_matches_method check (
        (geom is not null) = (location_method in ('code', 'name', 'point', 'polygon_mean'))
    ),
    constraint event_municipality_needs_department check (
        admin2_code is null or admin1_code is not null
    )
);
