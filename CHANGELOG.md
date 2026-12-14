# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-14

Module 2 (Advanced Databases), first part: a PostgreSQL + PostGIS store and an index study.

### Added

- `db/schema.sql`: normalized schema (country, dataset, hazard, admin1, admin2, event) with
  geography points and named constraints.
- `db.load`: bulk `COPY` into a staging table, every rule checked before writing (all bad
  rows reported, nothing written), then an idempotent upsert in one transaction that also
  deletes events gone from the file.
- `db/indexes.sql` and `db.bench`: four secondary indexes (B-tree, GiST, B-tree on the
  municipality foreign key, partial GIN full-text) and five queries timed with
  `EXPLAIN (ANALYZE, BUFFERS)` without and with them, plus build time, size and write cost.
- `disasterai db load` and `disasterai db bench`; extra `db` (psycopg).
- `reports/databases/`: the benchmark on the 49,888 events.
- CI runs the database tests against a `postgis/postgis:18-3.7` service container.

### Fixed

- 8 Canadian points written as latitude-longitude are swapped back; one Canadian event that
  ended before it started loses its end date (both counted in `quality.json`).
- Department-level Colombian rows no longer keep municipality codes missing from DIVIPOLA.
- Every hazard belongs to one group: new hazards `infestation` and `space_weather`; Canadian
  space debris is a technological accident.

## [0.2.0] - 2026-12-12

Module 1 (Principles of Data Analytics): four statistical questions about Colombia's emergencies.

### Added

- `analytics.stats`: chi-square independence with Cramér's V and adjusted residuals, monthly
  seasonality test scaled by month length, Kruskal-Wallis with Holm-adjusted pairwise
  Mann-Whitney tests next to an ANOVA on log1p and Levene's test, and a circular-shift
  permutation test for autocorrelated monthly series.
- `enso`: reader for NOAA's Oceanic Niño Index and NOAA's five-season El Niño / La Niña rule;
  the ONI file is now part of `disasterai download`.
- Natural regions of Colombia at department level.
- `analytics.questions`: seasonality, regional hazard mix, people affected per event, and
  monthly counts against the ONI after removing each calendar month's usual level.
- `disasterai analyze`: writes `reports/analytics/` (results.json, four figures, README.md).
- The report itself, built from the 2026-12-11 downloads.

## [0.1.0] - 2026-12-11

Module 0: one events table for Colombia and Canada.

### Added

- Shared event record (`Event`) with a CSV reader and writer.
- Hazard taxonomy: 17 shared hazards in four groups, mapping every UNGRD label and Canadian
  Disaster Database type code (`data/hazards.csv`).
- Colombia: reader for the three UNGRD releases (2019-2022, 2023-2024, 2025), DIVIPOLA
  gazetteer, code normalization, location by name for the 2025 release, and short names learned
  from earlier releases.
- Canada: reader for the Canadian Disaster Database XLSX extract, with WKT coordinates.
- `disasterai sources`, `disasterai download` and `disasterai build` commands; the build writes
  `events.csv` and a data-quality report (`quality.json`).

### Fixed

- Events outside Canada no longer keep coordinates that would place them on a map of Canada.
