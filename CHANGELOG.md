# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/).

## [0.9.0] - 2026-12-29

Module 5 (NLP), second part: the tools for a hand-labelled Spanish test set.

### Added

- `nlp.spanish`: 300 UNGRD incident reports of 2023 onwards, stratified by hazard (square-root
  allocation), near-copies dropped, 30 repeated for annotator consistency; numbers of seven
  digits or more and e-mail addresses masked.
- An Excel labelling sheet with a drop-down of HumAID's categories, the guide and hidden event
  ids; its reader; agreement and Cohen's kappa on the repeats; reports whose recorded counts
  point to a more urgent category than their label.
- `annotations/README.md`, the labelling guide (generated, kept equal by a test): categories in
  order of urgency with Spanish cue words, sampling, limits and licence.
- `disasterai spanish sheet` (refuses to overwrite a sheet without `--force`) and
  `disasterai spanish check`.

## [0.8.1] - 2026-12-27

`disasterai crisis-text` runs about 8 times faster (186 s instead of 1,484 s on the full HumAID
data) with byte-for-byte the same report.

### Changed

- The validation grid fits each TF-IDF block once and reuses it for all sixteen settings,
  instead of refitting the vectorizers for every cost and class weight.
- The grid's SVMs are fitted in separate processes: `--jobs` (default 4). The matrices are
  pickled to the workers, since joblib's memory-mapped files left them idle on Windows.
- Bootstrap intervals are computed from each resample's confusion matrix (under a second
  instead of over a minute), with the same resamples and the same intervals.
- The command prints each stage and its seconds to stderr.

## [0.8.0] - 2026-12-26

Module 5 (Natural Language Processing), first part, started ahead of the course: a crisis-tweet
baseline.

### Added

- HumAID (QCRI, CC BY-NC-SA 4.0) in the raw sources: three Parquet files read through DuckDB
  (`nlp.humaid`), since pyarrow is blocked on the development machine.
- `nlp.text`: tweet normalization and a near-copy check across splits.
- `nlp.baseline`: TF-IDF (words, optionally characters) and a linear SVM; sixteen settings
  compared on validation by macro F1, the chosen one refitted and tested once, with bootstrap
  intervals, per-category scores, the confusion matrix and the heaviest words.
- `nlp.report` and `disasterai crisis-text`; `reports/crisis_text/` committed (aggregates only,
  no tweet quoted).
- Extra `nlp` (DuckDB, scikit-learn, matplotlib).

## [0.7.0] - 2026-12-23

Module 4 (Data Warehousing), first part, started ahead of the course: a star schema.

### Added

- `warehouse/warehouse.sql`: `fact_event` (one row per event) with `dim_date` (Colombian
  season, ENSO phase), `dim_hazard`, `dim_place` (country, department, municipality, natural
  region) and `dim_source`; surrogate keys, unknown members, null measures kept null.
- `warehouse.build`: one-transaction load from the normalized store, upserting on natural
  keys so keys survive reloads; a fact count that does not match the events rolls back.
- `warehouse.check`: 16 reconciliation checks between the store and the star.
- `warehouse.export`: CSV files and `relationships.csv` for Power BI, shaped to its model
  rules; `warehouse.catalog` reads columns and foreign keys from the system catalogs.
- `warehouse.report` and `disasterai dw build | check | export | report`;
  `reports/warehouse/` committed.

### Changed

- Colombia's rainy months are defined once, in `colombia.RAINY_MONTHS`.

## [0.6.0] - 2026-12-21

Module 3 (Machine Learning), second part: reinforcement learning. Module 3 is done.

### Added

- `ml.relief`: a relief-team simulator replaying Colombian reports day by day (random order
  within a day); teams are busy three days at a severe event and one at a minor one. Scores
  are forward-chained (each year scored by models fitted on earlier years only). Policies:
  first come, first served; thresholds on the per-hazard rate and on the triage score; tabular
  Q-learning over free teams, score decile and season with a daily discount; and hindsight as
  the upper bound.
- Evaluation with the triage model's protocol: tuned on 2020-2023, discount chosen on 2024,
  tuned again on 2020-2024 and tested once on 2025, every policy on the same 200 report
  orders; paired differences and the spread of Q-learning seeds.
- `ml.relief_report` and `disasterai relief`: policies by number of teams, the learned rule,
  learning curves and a README whose findings are generated from the numbers;
  `reports/relief/` committed.

### Changed

- The triage dataset keeps each report's date and people affected (not as features).

## [0.5.0] - 2026-12-19

Module 3 (Machine Learning), first part: unsupervised profiles and a supervised triage model.

### Added

- `ml.profiles`: hazard mix per Colombian municipality, centred log-ratio transform, PCA,
  k-means with k chosen by silhouette among bootstrap-stable partitions.
- `ml.figures`, `ml.report` and `disasterai profiles`: profile mixes, a dot map per profile, a
  PCA biplot, `municipalities.csv` and a README; `reports/profiles/` committed.
- `ml.impact`: will a report affect 100+ people? Features known at report time (history from
  earlier dates only), time split 2019-2023 / 2024 / 2025, four models against a hazard-rate
  baseline, paired bootstrap interval, grouped permutation importance, top-10% triage view.
- `ml.impact_report` and `disasterai impact`: precision-recall curves, calibration and
  importance figures; `reports/impact/` committed.
- Extra `ml` (scikit-learn).

## [0.4.0] - 2026-12-17

Module 2 (Advanced Databases), second part: live alerts and concurrency. Module 2 is done.

### Added

- `live.usgs` and `live.gdacs`: readers and fetchers for the USGS earthquake feeds and the
  GDACS event list (paged), both without a key, into one `Alert` record.
- `db/live.sql`: `live_alert` keyed by source and id with the source's modification time as
  version, a trigger that keeps replaced versions, an `ingest_run` log, GiST indexes for
  alerts and municipality centres.
- `live.ingest`: one transaction per batch, newest version wins, stale versions counted,
  rows written in key order so parallel writers cannot deadlock, merged USGS ids resolved.
- `live.nearby`: nearest Colombian municipality (KNN `<->`) and its past events of the same
  hazard.
- `disasterai live fetch` (once or as a poller) and `disasterai live near`.
- Concurrency tests: a deliberate deadlock, eight parallel writers, the lost update under
  READ COMMITTED vs REPEATABLE READ vs an atomic update.

### Changed

- The test connection runs in autocommit, so `transaction()` blocks are real transactions.
- `sources.read_url` is shared by the raw downloads and the live feeds.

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
