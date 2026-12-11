# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/).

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
