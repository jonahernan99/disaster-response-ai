# Disaster Response AI

[![CI](https://github.com/jonahernan99/disaster-response-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/disaster-response-ai/actions/workflows/ci.yml)

An open-data toolkit for disaster response in **Canada, Colombia and the rest of the world**.
It will grow into four connected parts:

1. **Impact analytics:** who is affected by which hazards, where and when, from official
   disaster records of Canada and Colombia.
2. **Damage assessment:** building damage from before/after satellite images.
3. **Crisis-message NLP:** sorting messages written during an emergency (English, French and
   Spanish) into humanitarian categories, and summarizing situation reports.
4. **Operations dashboard:** one place where a response team can see all of the above.

Everything runs on free, public data and a single laptop GPU (plus free Kaggle notebooks for
long training runs). No paid APIs.

> **Status:** modules 0 (shared data), 1 (analytics), 2 (databases, including live alerts)
> and 3 (machine learning: profiles, triage model, relief simulator) are done; modules 4 (data
> warehousing: star schema) and 5 (NLP: a crisis-tweet baseline) were started ahead of the
> courses. The deep-learning module starts with the next term. Results are added only after they are measured and
> checked.

## One project, one module per course

This is the integrating project of my Master of Computer Science in Applied Artificial
Intelligence. Each course adds a module, so the project grows with the program. It is an
independent portfolio project, not coursework: it contains no assignment statements,
solutions or group work.

| Course | Term | Module in this project | Status |
|---|---|---|---|
| (all) | – | Module 0: one events table for Colombia and Canada, with a data-quality report | Done |
| Principles of Data Analytics | 1 | [Seasonality, regional mix, impacts and El Niño / La Niña](reports/analytics/README.md): chi-square, Kruskal-Wallis vs. ANOVA, permutation tests | Done |
| Advanced Databases | 1 | [PostgreSQL + PostGIS store, indexes and query plans](reports/databases/README.md); live USGS and GDACS alerts ingested by concurrent writers | Done |
| Machine Learning | 1 | [Hazard profiles of municipalities](reports/profiles/README.md) (PCA, k-means), a [triage model for severe emergencies](reports/impact/README.md) and a [relief-team simulator](reports/relief/README.md) (Q-learning against simple rules) | Done |
| Computational Linguistics / NLP | 2 | [Crisis-tweet classifier, linear baseline](reports/crisis_text/README.md) (HumAID); Spanish test set being labelled; next: transformers | In progress (started early) |
| Neural Networks and Deep Learning | 2 | Building-damage model (Siamese U-Net) trained on xBD | Planned |
| Data Warehousing and Visualization | 2 | [Star schema with reconciliation and a Power BI export](reports/warehouse/README.md); next: the operations dashboard | In progress (started early) |
| Image Processing and Pattern Recognition | 3 | Image registration, change detection, morphology; test on the 2026 Colombia earthquake | Planned |
| Foundations of LLMs | 3 | Local LLM summaries of situation reports (no paid APIs) | Planned |
| Advanced Topics in AI | 3 | Earth-observation foundation models | Planned |
| Ethical Considerations with AI | 5 | Audit: errors across countries and hazards, privacy, who is left out of the data | Planned |

## Data sources

All sources are public and free. Licences were checked on 2026-12-11; raw data is downloaded
by the code and never committed.

| Source | What it gives | Licence |
|---|---|---|
| [UNGRD emergencies](https://www.datos.gov.co/Ambiente-y-Desarrollo-Sostenible/Emergencias-UNGRD-/wwkg-r6te) (Colombia, datos.gov.co) | Emergencies reported to Colombia's disaster risk agency, 2019 onward, by municipality, with people affected and aid delivered | CC BY-SA 4.0 / CC BY 4.0 |
| [DIVIPOLA](https://www.datos.gov.co/d/gdxc-w37w) (Colombia, DANE) | Official municipality codes, names and coordinates | CC BY-SA 4.0 |
| [Canadian Disaster Database](https://open.canada.ca/data/en/dataset/1c3d15f9-9cfa-4010-8462-0d67e493d9b9) (Public Safety Canada) | Significant disasters since 1900, with deaths, evacuations and costs | Open Government Licence – Canada |
| [xBD / xView2](https://xview2.org) | Before/after satellite images with building damage labels | Non-commercial |
| [Copernicus EMS](https://mapping.emergency.copernicus.eu/) | Damage grading maps of real activations, including Colombia 2026 | Free, with attribution |
| [Maxar Open Data](https://maxar-opendata.s3.amazonaws.com/events/catalog.json) | Event imagery, including 2023 Canadian wildfires | CC BY-NC 4.0 |
| [HumAID](https://huggingface.co/datasets/QCRI/HumAID-all) | 77k labelled crisis tweets from 19 disasters | CC BY-NC-SA 4.0 |
| [Oceanic Niño Index](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php) (NOAA) | Monthly El Niño / La Niña indicator | Public domain |
| [USGS](https://earthquake.usgs.gov/earthquakes/feed/) and [GDACS](https://www.gdacs.org/) feeds | Live earthquake and global disaster alerts | Public |

Non-commercial sources are used for research and learning only.

## Module 0: one events table

`disasterai build` turns the official records of both countries into one table,
`data/processed/events.csv`, with one row per event and the same columns for every source:
dates, hazard, department/province and municipality, coordinates, deaths, injured, missing,
people and families affected, evacuated, homes destroyed or damaged, costs and the source's
own description. Built from the downloads of 2026-12-11:

| | Colombia (UNGRD) | Canada (CDD) |
|---|---|---|
| Events | 48,399 | 1,489 |
| Period | 2019-01-01 to 2025-12-31 | 1900-01-10 to 2022-12-22 |
| With coordinates | 48,206 (municipality centre) | 1,470 (point or polygon) |
| With a written description | 22,541 (Spanish, 2023 onward) | 1,489 (English) |
| Most frequent hazards | wildfire 20,993, flood 8,949, mass movement 8,724 | storm 369, flood 354, transport accident 154 |

The two databases are not equivalent and should not be compared directly. UNGRD logs every
emergency reported to it, however small; the Canadian Disaster Database keeps only significant
disasters (for example 10 or more deaths, or 100 or more people affected or evacuated). The
descriptions (22,541 Spanish situation notes and 1,489 English summaries) will feed the NLP
modules.

### Hazards

Each source names events its own way. [`data/hazards.csv`](src/disasterai/data/hazards.csv) maps
every raw label to one of 19 shared hazards (flood, wildfire, storm, mass movement, ...) in four
groups (natural, technological, conflict, other). Labels the table does not know become `other`
and are counted in the quality report; nothing is guessed.

### Problems found in the source data

Found while building the table; every fix is counted in `data/processed/quality.json`.

- **Wildfires were renamed.** UNGRD used `INCENDIO DE COBERTURA VEGETAL` until 2022 and
  `INCENDIO FORESTAL` from 2023. Counting only one label would make wildfires seem to appear
  or vanish; both map to `wildfire`.
- **Broken municipality codes.** Codes lose their leading zero (`5656` for `05656`) or are
  stored as numbers (`94,001.00`); both are normalized. 192 rows are recorded for a whole
  department, not a municipality, and stay at department level.
- **The 2025 release has no real codes.** Its DIVIPOLA column is a running number (`20045`,
  `20046`, ...), so its municipalities are found by department and municipality name instead.
- **Short names.** UNGRD writes `CALI` and `CUCUTA` where DANE writes `SANTIAGO DE CALI` and
  `SAN JOSÉ DE CÚCUTA`. Such names are learned from earlier rows whose code and department
  agree, looking only inside the department (`MANAURE` in Cesar is not `MANAURE` in
  La Guajira).
  - *Check:* learning from 2019-2022 only, name lookup agrees with the official code in
    16,003 of 16,003 valid 2023-2024 rows. It places 6,479 of the 6,506 rows of 2025 at
    municipality level; the other 27 are whole-department events or Belén de Bajirá, a
    municipality missing from the DIVIPOLA table.
- **Bogotá under Cundinamarca.** 232 rows name a department that disagrees with their code,
  mostly Bogotá filed under Cundinamarca; the code wins.
- **Lost accents.** Some labels contain the Unicode replacement character where an accented
  letter was (`INUNDACI�N`); it matches exactly one letter.
- **Canada stops in 2022.** The open-data extract was updated in February 2026, but its latest
  event is from December 2022. 149 events span several provinces and 19 happened outside
  Canada; those keep no province or no coordinates.
- **Swapped coordinates and an impossible end date.** 8 Canadian points are written as
  `latitude longitude` instead of WKT's `longitude latitude` (Sept-Îles, Quebec, came out at
  latitude -66); they are swapped back only when the swapped point lands in Canada. One 1941
  epidemic ends in 1914; the end date is dropped. Both turned up while designing the database
  constraints of module 2.
- **Yearly counts swing a lot.** Colombia logged 3,945 events in 2021 and 13,665 in 2022.
  The analytics module links part of this to La Niña (below), but reporting changes cannot be
  ruled out.

## Module 1: analytics

Four questions about Colombia's 48,399 reported emergencies, answered in the
[analytics report](reports/analytics/README.md) (`disasterai analyze`), with effect sizes next to
every p-value:

1. **Seasonality.** Every hazard follows the climate: floods peak in April-June and
   October-November, landslides in March-June and November, wildfires in January-March and
   September (months with at least 1.2 times the events their length predicts).
2. **Regions.** The hazard mix differs by natural region, modestly (Cramér's V 0.15): wildfires
   are over-represented in Orinoquía and landslides in the Andes.
3. **Impacts.** A random flood affects more people than a random landslide 70% of the time.
   Counts are skewed and Levene's test rejects equal variances, so rank tests (Kruskal-Wallis,
   Holm-adjusted pairs) are used instead of ANOVA.
4. **El Niño / La Niña.** After removing each calendar month's usual level, monthly floods and
   landslides fall as the Oceanic Niño Index rises (Spearman -0.72) and wildfires rise with it
   (+0.44). A circular-shift permutation test, which respects that neighbouring months are
   alike, gives p = 0.016 for both, its smallest possible value. Seven years hold only one
   La Niña and one El Niño, so this is consistent with ENSO driving part of the variation, not
   a measure of how much.

![El Niño / La Niña and monthly emergencies in Colombia](reports/analytics/figures/enso.png)

## Module 2: databases

`disasterai db load` puts the events table into **PostgreSQL 18 + PostGIS**
([schema](src/disasterai/db/schema.sql)):

- **Normalized design.** Countries, datasets, hazards, departments/provinces and the 1,122
  DIVIPOLA municipalities are reference tables; an event stores only codes and a geography
  point. Every rule is a named constraint (dates in order, counts not negative, a cost has a
  currency, a mapped event has a point, a municipality belongs to the event's department).
- **One transaction, reported in full, idempotent.** Events are bulk-copied into a staging
  table and every rule is checked there first, so a bad build lists all its bad rows (rule,
  count, examples) and writes nothing. Valid rows are upserted: a second load of the same
  file reports 49,888 unchanged and writes nothing.
- **The constraints found real errors.** Checking the data against them turned up a 1941
  epidemic that ended in 1914 and 8 Canadian points with latitude and longitude swapped (no
  constraint catches those: latitude -66 is valid, just not in Quebec). The first load then
  rejected 9 Colombian rows whose municipality codes do not exist and a hazard filed under
  three groups. All were fixed in module 0 (above), not patched in the database.

`disasterai db bench` times five questions with `EXPLAIN (ANALYZE, BUFFERS)` without and with
four secondary indexes ([report](reports/databases/README.md)):

| Question | No index | With index | Index |
|---|---:|---:|---|
| Events within 30 km of Mocoa | 99 ms | 0.35 ms | GiST on the geography points |
| The 20 most recent events in Medellín | 7.1 ms | 0.03 ms | B-tree on the municipality foreign key, newest first |
| Spanish notes mentioning "avenida torrencial" | 1,188 ms | 32 ms | GIN full-text index, partial (Colombia) |
| Floods in April-June 2022 | 5.0 ms | 0.34 ms | B-tree (hazard, start date) |
| Events per month and hazard (every row) | 26 ms | 23 ms | none can help |

The price: the indexes take 10.9 MB next to 21.3 MB of table data, and inserting every event
goes from 164 ms to 3,049 ms. A test checks that each query can actually use its index;
an expression that differs from the index's would silently fall back to a full scan.

![Median execution time without and with indexes](reports/databases/figures/indexes.png)

### Live alerts: versions, parallel writers, nearest municipality

`disasterai live fetch` reads two public feeds that need no key, the USGS earthquake feed and
GDACS (the UN / European Commission global disaster alert system), and can run as a poller
(`--times`, `--every`). Feeds re-send the same alert many times, revised and not always in
order, so ([`live.sql`](src/disasterai/db/live.sql),
[`ingest.py`](src/disasterai/live/ingest.py)):

- **The newest version wins.** An alert is one row keyed by source and id; the source's own
  modification time is its version, and the upsert replaces a row only with a strictly newer
  one. An old version that arrives late is counted as stale and changes nothing. A trigger
  keeps every replaced version, and every run is logged with counts that must add up.
- **Parallel writers do not deadlock.** Rows are written in key order, so two runs that share
  alerts take their row locks in the same order and one simply waits. Tested with eight
  writers sending overlapping batches in shuffled orders: with key order, 0 deadlocks in 15
  runs; with the order made random, the same test deadlocked in 5 of 5 runs.
- **Isolation levels, shown in tests.** A read-then-write increment loses an update under
  READ COMMITTED, REPEATABLE READ refuses it with a serialization failure, and an update that
  computes the new value itself (what the upsert does) needs no retry.
- **Feeds are checked, not trusted.** USGS events merged under a new id replace their old
  rows. GDACS answers 100 events per page; asking it for tsunamis (`TS`) silently turns the
  whole request into earthquakes only, so that code is not requested.

A real run on 2026-12-17: the USGS week of magnitude 4.5+ held 110 earthquakes; GDACS's last
30 days held 1,308 events (772 wildfires, 470 earthquakes, 45 floods, 13 droughts, 7 storms,
1 volcano) in 14 pages. A second round a few seconds later stored 1 updated alert and left
1,307 unchanged.

`disasterai live near` puts the alerts in local context: the nearest Colombian municipality
(PostGIS's `<->` nearest-neighbour search on a GiST index), the distance to its centre, and
how many events of the same hazard UNGRD recorded there since 2019. On 2026-12-17 three
earthquakes of the last 30 days were within 100 km of a municipality, all in Chocó.

## Module 3: machine learning

**Hazard profiles** (`disasterai profiles`, [report](reports/profiles/README.md)). Which mixes
of hazards do Colombian municipalities report? The shares of floods, landslides, wildfires,
storms, structural fires and the rest are compositional, so 957 municipalities with at least
10 located events are compared in centred log-ratio space with PCA and k-means; the volume of
events, which depends on size and reporting, is kept out of the clustering. The number of
profiles is the best silhouette among the k that survive bootstrap resampling:

| Profile | Municipalities | Where | Median people affected / year |
|---|---:|---|---:|
| Wildfires (35%) and landslides (34%) | 460 | 64% of Andean municipalities | 92 |
| Wildfires (65%) | 324 | 62% of Caribbean, 77% of Orinoquía municipalities | 191 |
| Floods (46%) and storms (18%) | 173 | 33% of Caribbean, 28% of Pacific municipalities | 1,162 |

The silhouette is 0.23: the profiles are stable tendencies (bootstrap adjusted Rand index
0.85), not separate groups, and k = 2 scores almost the same. The report says so.

![Hazard mix of each profile](reports/profiles/figures/mixes.png)

**Triage model** (`disasterai impact`, [report](reports/impact/README.md)). When an emergency is
reported, can we tell which reports will affect 100 or more people, using only what is known
at report time (hazard, region, month, El Niño index, the history of the place counted from
earlier dates only)? Split by time: trained on 2019-2023, model chosen on 2024, tested once on
2025.

| On 2025 reports (3,527, 16% severe) | Average precision | Severe events found in the top 10% |
|---|---:|---:|
| Hazard-rate baseline | 0.34 | 18% |
| Random forest (chosen on 2024) | 0.54 (95% CI 0.50-0.58) | 41% |

Hazard, the history of the place and the region carry the model; the El Niño index and the
month add nothing measurable to the size of a single report, although they shape how many
reports there are (module 1). Gradient boosting scored a little higher on 2025 (0.56), inside
the interval; the choice made on 2024 stands.

![Precision against recall on the 2025 reports](reports/impact/figures/pr_curves.png)

**Relief-team simulator** (`disasterai relief`, [report](reports/relief/README.md)). A few
response teams, and reports arriving day by day: while a team is free, send it now or keep it
for a worse report tomorrow? A team at a severe event is busy for three days, at a minor one
for one. The 2025 reports are replayed (random order within each day, 200 orders) with scores
from models fitted on earlier years only. Rules and Q-learning were tuned on 2020-2024; the
discount of Q-learning was chosen on 2024.

| Severe events reached in 2025 (of 573) | 2 teams | 4 teams | 8 teams | 16 teams |
|---|---:|---:|---:|---:|
| First come, first served | 85 | 163 | 293 | 446 |
| Threshold on the per-hazard rate | 118 | 221 | 358 | 454 |
| Threshold on the triage score | 128 | 226 | 360 | 462 |
| Q-learning (free teams, score decile, season) | 130 | 227 | 366 | 467 |
| Hindsight (knows which reports are severe) | 186 | 320 | 451 | 528 |

A risk score matters most when teams are scarce (+51% over first come with 2 teams), and most
of that gain comes from skipping hazards that are rarely severe. Q-learning adds 0.7-2.1% over a
well-tuned threshold, clear only with 16 teams; it had looked better on 2024, where its
discount was chosen. The gap to hindsight is the score's, not the dispatch rule's.

![Policies compared by number of teams](reports/relief/figures/policies.png)

## Module 4: data warehousing (started early)

**Star schema** (`disasterai dw report`, [report](reports/warehouse/README.md)). The store of
module 2 is shaped for correct writes; reports want few joins and the attributes people slice
by. `fact_event` keeps one row per event and points to four dimensions: dates (with
Colombia's season and NOAA's ENSO phase), hazards, places (country, department, municipality,
natural region) and sources. Surrogate keys survive reloads, unknown members keep every key
not null, and a count the source did not record stays null instead of becoming zero.

- Full load of 49,888 events in 2.2 s, in one transaction; an immediate reload changes nothing.
- 16 reconciliation checks compare the star with the store, from totals to people affected by
  department and events by municipality; all pass, and a test shows they catch tampered facts.
- `disasterai dw export` writes CSV files and the relationships for Power BI, shaped to its
  rules (no blank dates in the date table, one active relationship per pair of tables); the
  report lists starting DAX measures.

## Module 5: crisis-message NLP (started early)

**Crisis-tweet classifier** (`disasterai crisis-text`, [report](reports/crisis_text/README.md)).
During a disaster, requests for help are buried among damage reports, warnings and sympathy.
HumAID labels 76,484 English tweets from 19 disasters with ten humanitarian categories; this
baseline (TF-IDF of words and characters, linear SVM, settings chosen on the validation split,
tested once on the authors' test split) is the bar for the transformer models of the course.

| On 15,160 test tweets | Macro F1 | Weighted F1 |
|---|---:|---:|
| Most frequent category | 0.04 | 0.12 |
| TF-IDF + linear SVM | 0.73 (95% CI 0.72-0.74) | 0.75 (0.75-0.76) |

Injured or dead people (F1 0.90) and displaced people (0.87) are easy; requests or urgent
needs, the category responders most need to find, reaches only 0.56, and 19% of requests are
read as offers of rescue or donations. No test tweet has a near-copy in training. Some of the
heaviest words name past disasters (Irma), which a new disaster will not share; the release
gives no event per tweet, so that cannot be tested yet.

![F1 by category](reports/crisis_text/figures/per_class.png)

**Spanish test set** (`disasterai spanish`, [labelling guide](annotations/README.md); labelling
in progress). HumAID is English, so 300 Spanish UNGRD incident reports from 2023 onwards are
being labelled by hand with the same ten categories, stratified by hazard, with 30 shown twice
to measure the annotator's consistency (Cohen's kappa). They are official reports, not tweets:
a score on them mixes a change of language with a change of genre. The comments name people
and carry identity card and phone numbers, so their text never enters the repository: the
sheet is written outside it with long numbers masked, and only event ids and labels are
committed.

## Usage

```bash
pip install -e ".[dev]"
disasterai sources            # every raw file, with its licence and URL
disasterai download           # about 40 MB into data/raw
disasterai build              # data/processed/events.csv and quality.json
disasterai analyze            # reports/analytics: results.json, figures, README.md

# module 2: needs PostgreSQL with PostGIS (CI uses the postgis/postgis:18-3.7 image)
export DISASTERAI_DSN=postgresql://postgres@localhost:5432/disaster
disasterai db load            # tables, constraints and indexes; safe to run again
disasterai db bench           # reports/databases: results.json, figure, README.md
disasterai live fetch         # USGS + GDACS once; --times 12 --every 300 to poll for an hour
disasterai live near --km 100 # recent alerts near Colombian municipalities, with their history
disasterai dw report          # module 4: star schema in schema "warehouse", reconciled
disasterai dw export          # data/warehouse: CSV files and relationships for Power BI

# module 3: needs the ml extra (scikit-learn)
disasterai profiles           # reports/profiles: hazard profiles of municipalities
disasterai impact             # reports/impact: triage model, tested on the last year
disasterai relief             # reports/relief: relief-team simulator, about 6 minutes

# module 5: needs the nlp extra (DuckDB, scikit-learn); HumAID comes with `download`
disasterai crisis-text        # reports/crisis_text: crisis-tweet baseline, about 3-4 minutes
disasterai spanish sheet      # data/labelling: Excel sheet of 300 Spanish reports to label
disasterai spanish check --labels annotations/ungrd-spanish.csv  # progress, kappa, second looks
```

The database tests run when `DISASTERAI_TEST_DSN` points to such a server (each test works in
its own throw-away schema) and are skipped otherwise.

## Licence

Code: MIT. Each dataset keeps its own licence (table above).
