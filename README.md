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

> **Status:** early. Module 0 (data) is in progress. Results are added only after they are
> measured and checked.

## One project, one module per course

This is the integrating project of my Master of Computer Science in Applied Artificial
Intelligence. Each course adds a module, so the project grows with the program. It is an
independent portfolio project, not coursework: it contains no assignment statements,
solutions or group work.

| Course | Term | Module in this project | Status |
|---|---|---|---|
| Principles of Data Analytics | 1 | Hypothesis tests, ANOVA, non-parametric tests and seasonality of disaster impacts | Planned |
| Advanced Databases | 1 | PostgreSQL + PostGIS store: indexes, query plans, transactions, streaming ingestion of live alerts | Planned |
| Machine Learning | 1 | Impact prediction, risk profiles of municipalities (clustering, PCA), a small reinforcement-learning relief-allocation simulator | Planned |
| Computational Linguistics / NLP | 2 | Crisis-message classifier; cross-lingual evaluation on Spanish | Planned |
| Neural Networks and Deep Learning | 2 | Building-damage model (Siamese U-Net) trained on xBD | Planned |
| Data Warehousing and Visualization | 2 | Star schema and Power BI operations dashboard | Planned |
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
| [USGS](https://earthquake.usgs.gov/earthquakes/feed/) and [GDACS](https://www.gdacs.org/) feeds | Live earthquake and global disaster alerts | Public |

Non-commercial sources are used for research and learning only.

## Install

```bash
pip install -e ".[dev]"
disasterai --version
```

## Licence

Code: MIT. Each dataset keeps its own licence (table above).
