-- Secondary indexes for the events table. Primary keys and unique constraints already have
-- their own indexes; foreign keys do NOT get one automatically in PostgreSQL.
-- `disasterai db bench` drops and recreates exactly these to measure what each one buys.

-- Hazard and period, the most common filter of the analytics module.
create index if not exists event_hazard_start_idx on event (hazard, start_date);

-- Distance queries ("events within 30 km of a town") on the geography column.
create index if not exists event_geom_idx on event using gist (geom);

-- History of one municipality; also covers the admin2 foreign key.
create index if not exists event_admin2_start_idx
    on event (country_code, admin2_code, start_date);

-- Full-text search of the Spanish UNGRD situation notes.
create index if not exists event_description_es_idx on event
    using gin (to_tsvector('spanish', coalesce(description, '')))
    where country_code = 'CO';
