"""Command-line interface: ``disasterai <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from disasterai import __version__

DEFAULT_RAW = Path("data/raw")
DEFAULT_PROCESSED = Path("data/processed")
SPANISH_SHEET = Path("data/labelling/ungrd-spanish.xlsx")  # outside git: report texts


def cmd_sources(args: argparse.Namespace) -> int:
    from disasterai.sources import raw_sources

    for source in raw_sources():
        print(f"{source.filename}\n  {source.description}\n  {source.licence}\n  {source.url}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from disasterai.sources import download

    download(args.raw, force=args.force)
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from disasterai.build import build

    report = build(args.raw, args.out)
    print(f"wrote {report['events']} events to {args.out / 'events.csv'}")
    for country, summary in report["countries"].items():
        print(
            f"  {country}: {summary['events']} events, "
            f"{summary['first_date']} to {summary['last_date']}, "
            f"{summary['with_coordinates']} with coordinates"
        )
    print(f"data-quality report: {args.out / 'quality.json'}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from datetime import date

    from disasterai.analytics.report import write_report
    from disasterai.enso import read_oni
    from disasterai.events import read_events

    downloaded = date.fromtimestamp(args.oni.stat().st_mtime).isoformat()
    note = (
        f"file downloaded {downloaded}; NOAA revises past values when it updates its base "
        "period, so older tables can differ slightly"
    )
    results = write_report(read_events(args.events), read_oni(args.oni), args.out, note)
    print(f"analysed {results['events']} Colombian events; report in {args.out / 'README.md'}")
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    from disasterai.events import read_events
    from disasterai.ml.profiles import fit_profiles, municipality_table
    from disasterai.ml.report import write_report

    table = municipality_table(read_events(args.events), min_events=args.min_events)
    profiles = fit_profiles(table, k=args.k, boots=args.boots)
    path = write_report(profiles, args.out)
    sizes = [int((profiles.labels == c).sum()) for c in range(profiles.k)]
    print(f"{len(table.codes)} municipalities in {profiles.k} profiles:")
    for number, (name, size) in enumerate(zip(profiles.names(), sizes, strict=True), start=1):
        print(f"  {number}. {name}: {size}")
    print(f"report: {path}")
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    from disasterai.enso import read_oni
    from disasterai.events import read_events
    from disasterai.ml.impact import build_dataset, evaluate
    from disasterai.ml.impact_report import write_report

    dataset = build_dataset(read_events(args.events), read_oni(args.oni))
    evaluation = evaluate(dataset, draws=args.draws)
    path = write_report(evaluation, args.out)
    chosen = evaluation.test[evaluation.chosen]
    base = next(v for k, v in evaluation.test.items() if k.endswith("(baseline)"))
    print(
        f"chosen on validation: {evaluation.chosen}; test average precision "
        f"{chosen['average_precision']:.3f} (baseline {base['average_precision']:.3f})"
    )
    print(f"report: {path}")
    return 0


def cmd_relief(args: argparse.Namespace) -> int:
    from disasterai.enso import read_oni
    from disasterai.events import read_events
    from disasterai.ml.impact import build_dataset
    from disasterai.ml.relief import evaluate, forward_scores
    from disasterai.ml.relief_report import write_report

    stream = forward_scores(build_dataset(read_events(args.events), read_oni(args.oni)))
    settings = {
        "orderings": args.orderings,
        "episodes": args.episodes,
        "seeds": args.seeds,
        "free_cap": args.free_cap,
    }
    evaluations = evaluate(stream, teams=tuple(args.teams), **settings)
    path = write_report(evaluations, settings, args.out)
    for row in evaluations:
        reached = {name: f"{v['severe_reached']:.0f}" for name, v in row["test"].items()}
        print(
            f"{row['teams']:>3} teams: first come {reached['first come, first served']}, "
            f"triage threshold {reached['triage threshold']}, "
            f"Q-learning {reached['Q-learning']}, hindsight {reached['hindsight']} severe events"
        )
    print(f"report: {path}")
    return 0


def cmd_spanish_sheet(args: argparse.Namespace) -> int:
    from disasterai.events import read_events
    from disasterai.nlp import spanish

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists and may hold labels; give --force to replace it")
    candidates = spanish.reports(read_events(args.events))
    items = spanish.sample(candidates, size=args.size, repeats=args.repeats, seed=args.seed)
    spanish.write_sheet(items, args.out)
    print(
        f"{len(items)} items ({len(items) - len({r.event_id for r in items})} repeats) "
        f"from {len(candidates):,} Spanish reports: {args.out}"
    )
    return 0


def cmd_spanish_check(args: argparse.Namespace) -> int:
    from disasterai.events import read_events
    from disasterai.nlp import spanish
    from disasterai.nlp.humaid import LABELS

    items = spanish.read_sheet(args.sheet)
    done = [i for i in items if i.label is not None]
    skipped = sum(i.label == spanish.SKIP for i in done)
    print(f"labelled {len(done)} of {len(items)} items ({skipped} skipped)")
    agreement = spanish.repeats(items)
    if agreement["pairs"]:
        print(
            f"repeats: {agreement['pairs']} pairs, {agreement['agreement']:.0%} the same, "
            f"Cohen's kappa {agreement['kappa']:.2f}"
        )
    events = {e.event_id: e for e in read_events(args.events)}
    for row in spanish.disagreements(items, events):
        counts = ", ".join(f"{k} {v}" for k, v in row["counts"].items())
        print(
            f"item {row['item']}: labelled {LABELS[row['label']]}, but the source records {counts}"
        )
    if args.labels:
        labels = spanish.first_labels(items)
        spanish.write_labels(labels, args.labels)
        print(f"{len(labels)} labels: {args.labels}")
    return 0


def cmd_crisis_text(args: argparse.Namespace) -> int:
    from disasterai.nlp.baseline import evaluate
    from disasterai.nlp.humaid import read_humaid
    from disasterai.nlp.report import write_report

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    evaluation = evaluate(read_humaid(args.raw), draws=args.draws, jobs=args.jobs, log=log)
    path = write_report(evaluation, args.out)
    test, majority = evaluation.test, evaluation.majority
    print(
        f"test macro F1 {test['macro_f1']:.3f}, weighted F1 {test['weighted_f1']:.3f} "
        f"(most frequent category: {majority['macro_f1']:.3f}, {majority['weighted_f1']:.3f})"
    )
    print(f"report: {path}")
    return 0


def _dsn(args: argparse.Namespace) -> str:
    import os

    from disasterai.db import DSN_ENVIRONMENT

    dsn = args.dsn or os.environ.get(DSN_ENVIRONMENT)
    if not dsn:
        raise SystemExit(f"give --dsn or set {DSN_ENVIRONMENT}")
    return dsn


def cmd_db_load(args: argparse.Namespace) -> int:
    from disasterai import colombia
    from disasterai.db import connect, create_schema
    from disasterai.db.bench import create_indexes
    from disasterai.db.load import LoadError, load_events
    from disasterai.events import read_events

    dsn = _dsn(args)
    events = read_events(args.events)
    with connect(dsn) as conn:
        create_schema(conn)
        try:
            report = load_events(conn, events, args.raw / colombia.DIVIPOLA_FILE)
        except LoadError as error:
            print(error, file=sys.stderr)
            return 1
        create_indexes(conn)
    print(
        f"{report.staged} events: {report.inserted} inserted, {report.updated} updated, "
        f"{report.unchanged} unchanged, {report.deleted} deleted"
    )
    print("reference rows: " + ", ".join(f"{k} {v}" for k, v in report.reference.items()))
    return 0


def _warehouse(args: argparse.Namespace):
    from disasterai.db import connect
    from disasterai.warehouse.build import use_warehouse_schema

    conn = connect(_dsn(args))
    conn.autocommit = True  # each load is its own explicit transaction
    use_warehouse_schema(conn, args.schema)
    return conn


def _oni(path: Path) -> dict:
    from disasterai.enso import read_oni

    if path.exists():
        return read_oni(path)
    print(f"no ONI file at {path}: ENSO columns left empty", file=sys.stderr)
    return {}


def _print_checks(results) -> int:
    failed = [r for r in results if not r.passed]
    for result in failed:
        print(f"FAILED {result.name}: {result.summary}", file=sys.stderr)
    print(f"reconciliation: {len(results) - len(failed)} of {len(results)} checks pass")
    return 1 if failed else 0


def cmd_dw_build(args: argparse.Namespace) -> int:
    from disasterai.warehouse.build import build
    from disasterai.warehouse.check import reconcile

    with _warehouse(args) as conn:
        report = build(conn, _oni(args.oni))
        print(
            f"{report.facts} facts: {report.inserted} inserted, {report.updated} updated, "
            f"{report.unchanged} unchanged, {report.deleted} deleted"
        )
        print("dimensions: " + ", ".join(f"{k} {v}" for k, v in report.dimensions.items()))
        return _print_checks(reconcile(conn))


def cmd_dw_check(args: argparse.Namespace) -> int:
    from disasterai.warehouse.check import reconcile

    with _warehouse(args) as conn:
        return _print_checks(reconcile(conn))


def cmd_dw_export(args: argparse.Namespace) -> int:
    from disasterai.warehouse.export import export

    with _warehouse(args) as conn:
        written = export(conn, args.out)
    print(", ".join(f"{table} {rows}" for table, rows in written.items()))
    print(f"CSV files and relationships.csv in {args.out}")
    return 0


def cmd_dw_report(args: argparse.Namespace) -> int:
    import time

    from disasterai.warehouse.build import build
    from disasterai.warehouse.check import reconcile
    from disasterai.warehouse.report import results, write_report

    oni = _oni(args.oni)
    with _warehouse(args) as conn:
        start = time.perf_counter()
        first = build(conn, oni)
        middle = time.perf_counter()
        again = build(conn, oni)
        end = time.perf_counter()
        checks = reconcile(conn)
        res = results(conn, first, middle - start, again, end - middle, checks)
    path = write_report(res, args.out)
    print(f"report: {path}")
    return _print_checks(checks)


def cmd_db_bench(args: argparse.Namespace) -> int:
    from disasterai.db import connect
    from disasterai.db.bench import run
    from disasterai.db.report import write_report

    with connect(_dsn(args)) as conn:
        results = run(conn, repeat=args.repeat)
    path = write_report(results, args.out)
    for query in results["queries"]:
        print(
            f"{query['name']}: {query['without']['median_ms']:.2f} ms -> "
            f"{query['with']['median_ms']:.2f} ms (x{query['speedup']:g})"
        )
    print(f"report: {path}")
    return 0


def fetch_alerts(source: str, args: argparse.Namespace):
    from collections import Counter
    from datetime import date, timedelta

    from disasterai.live import gdacs, usgs

    skipped: Counter = Counter()
    if source == "usgs":
        alerts = usgs.fetch(args.feed, skipped)
    else:
        today = date.today()
        alerts = gdacs.fetch(today - timedelta(days=args.days), today, skipped=skipped)
    return alerts, skipped


def cmd_live_fetch(args: argparse.Namespace) -> int:
    import time

    from disasterai.db import connect, create_schema
    from disasterai.live.ingest import create_live_schema, ingest

    sources = ["usgs", "gdacs"] if args.source == "all" else [args.source]
    failures = 0
    with connect(_dsn(args)) as conn:
        create_schema(conn)
        create_live_schema(conn)
        for round_number in range(1, args.times + 1):
            for source in sources:
                try:
                    alerts, skipped = fetch_alerts(source, args)
                except OSError as error:  # a poller survives a network failure
                    failures += 1
                    print(f"{source}: fetch failed: {error}", file=sys.stderr)
                    continue
                report = ingest(conn, source, alerts)
                note = f", skipped {dict(skipped)}" if skipped else ""
                print(
                    f"{source}: {report.fetched} alerts: {report.inserted} new, "
                    f"{report.updated} updated, {report.unchanged} unchanged, "
                    f"{report.stale} stale, {report.merged} merged (run {report.run_id}){note}"
                )
            if round_number < args.times:
                time.sleep(args.every)
    return 1 if failures == args.times * len(sources) else 0


def cmd_live_near(args: argparse.Namespace) -> int:
    from disasterai.db import connect
    from disasterai.live.nearby import near_colombia

    with connect(_dsn(args)) as conn:
        rows = near_colombia(conn, km=args.km, days=args.days)
    if not rows:
        print(f"no alert of the last {args.days} days within {args.km:g} km of a municipality")
    for row in rows:
        level = row["alert_level"] or "no level"
        print(
            f"{row['event_time']:%Y-%m-%d} {row['source']} {row['hazard']} ({level}): "
            f"{row['title']}, {row['km']} km from {row['municipality']} ({row['department']}); "
            f"{row['past_events']} past {row['hazard']} events there"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="disasterai",
        description="Open-data disaster response toolkit for Canada, Colombia and the world.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")

    sources = commands.add_parser("sources", help="list the raw data sources and licences")
    sources.set_defaults(func=cmd_sources)

    download = commands.add_parser("download", help="download the raw data")
    download.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw data folder")
    download.add_argument("--force", action="store_true", help="download again")
    download.set_defaults(func=cmd_download)

    build = commands.add_parser("build", help="build data/processed/events.csv")
    build.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw data folder")
    build.add_argument("--out", type=Path, default=DEFAULT_PROCESSED, help="output folder")
    build.set_defaults(func=cmd_build)

    analyze = commands.add_parser("analyze", help="write the analytics report (module 1)")
    analyze.add_argument(
        "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
    )
    analyze.add_argument(
        "--oni", type=Path, default=DEFAULT_RAW / "oni.ascii.txt", help="NOAA ONI file"
    )
    analyze.add_argument(
        "--out", type=Path, default=Path("reports/analytics"), help="report folder"
    )
    analyze.set_defaults(func=cmd_analyze)

    profiles = commands.add_parser(
        "profiles", help="hazard profiles of Colombian municipalities (module 3)"
    )
    profiles.add_argument(
        "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
    )
    profiles.add_argument(
        "--out", type=Path, default=Path("reports/profiles"), help="report folder"
    )
    profiles.add_argument(
        "--min-events", type=int, default=10, help="leave out municipalities with fewer events"
    )
    profiles.add_argument(
        "--k", type=int, default=None, help="number of profiles (default: chosen)"
    )
    profiles.add_argument("--boots", type=int, default=50, help="bootstrap samples per k")
    profiles.set_defaults(func=cmd_profiles)

    impact = commands.add_parser(
        "impact", help="triage model: will a report affect 100+ people? (module 3)"
    )
    impact.add_argument(
        "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
    )
    impact.add_argument(
        "--oni", type=Path, default=DEFAULT_RAW / "oni.ascii.txt", help="NOAA ONI file"
    )
    impact.add_argument("--out", type=Path, default=Path("reports/impact"), help="report folder")
    impact.add_argument("--draws", type=int, default=1000, help="bootstrap draws")
    impact.set_defaults(func=cmd_impact)

    relief = commands.add_parser(
        "relief", help="relief-team simulator: rules against Q-learning (module 3)"
    )
    relief.add_argument(
        "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
    )
    relief.add_argument(
        "--oni", type=Path, default=DEFAULT_RAW / "oni.ascii.txt", help="NOAA ONI file"
    )
    relief.add_argument("--out", type=Path, default=Path("reports/relief"), help="report folder")
    relief.add_argument(
        "--teams", type=int, nargs="+", default=[2, 4, 8, 16], help="numbers of teams to compare"
    )
    relief.add_argument(
        "--orderings", type=int, default=200, help="random orders of each day's reports"
    )
    relief.add_argument("--episodes", type=int, default=5000, help="Q-learning episodes")
    relief.add_argument("--seeds", type=int, default=3, help="Q-learning seeds")
    relief.add_argument(
        "--free-cap", type=int, default=4, help="merge states with this many free teams or more"
    )
    relief.set_defaults(func=cmd_relief)

    db = commands.add_parser("db", help="PostgreSQL + PostGIS store (module 2)")
    db_commands = db.add_subparsers(dest="db_command", metavar="db_command", required=True)
    db_load = db_commands.add_parser(
        "load", help="create the tables and load the events (one transaction, idempotent)"
    )
    _add_dsn(db_load)
    db_load.add_argument(
        "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
    )
    db_load.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW, help="raw data folder (for DIVIPOLA)"
    )
    db_load.set_defaults(func=cmd_db_load)

    db_bench = db_commands.add_parser(
        "bench", help="time five queries without and with the secondary indexes"
    )
    _add_dsn(db_bench)
    db_bench.add_argument("--repeat", type=int, default=15, help="timed runs per query")
    db_bench.add_argument(
        "--out", type=Path, default=Path("reports/databases"), help="report folder"
    )
    db_bench.set_defaults(func=cmd_db_bench)

    crisis_text = commands.add_parser(
        "crisis-text", help="classify HumAID crisis tweets: linear baseline (module 5)"
    )
    crisis_text.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW, help="raw data folder (HumAID Parquet files)"
    )
    crisis_text.add_argument(
        "--out", type=Path, default=Path("reports/crisis_text"), help="report folder"
    )
    crisis_text.add_argument("--draws", type=int, default=1000, help="bootstrap draws")
    crisis_text.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="processes for the validation grid (default: 4; 1 fits in this process)",
    )
    crisis_text.set_defaults(func=cmd_crisis_text)

    spanish = commands.add_parser(
        "spanish", help="hand-labelled Spanish test set from UNGRD reports (module 5)"
    )
    spanish_commands = spanish.add_subparsers(
        dest="spanish_command", metavar="spanish_command", required=True
    )
    sheet = spanish_commands.add_parser("sheet", help="write the Excel sheet to label")
    check = spanish_commands.add_parser(
        "check", help="read the sheet: progress, consistency, reports worth a second look"
    )
    for command in (sheet, check):
        command.add_argument(
            "--events", type=Path, default=DEFAULT_PROCESSED / "events.csv", help="events table"
        )
    sheet.add_argument("--out", type=Path, default=SPANISH_SHEET, help="sheet to write")
    sheet.add_argument("--size", type=int, default=300, help="reports to label")
    sheet.add_argument("--repeats", type=int, default=30, help="reports shown twice")
    sheet.add_argument("--seed", type=int, default=0)
    sheet.add_argument("--force", action="store_true", help="replace an existing sheet")
    check.add_argument("--sheet", type=Path, default=SPANISH_SHEET, help="labelled sheet")
    check.add_argument(
        "--labels",
        type=Path,
        help="also write event ids and labels here (no text), e.g. annotations/ungrd-spanish.csv",
    )
    sheet.set_defaults(func=cmd_spanish_sheet)
    check.set_defaults(func=cmd_spanish_check)

    dw = commands.add_parser("dw", help="star schema for reporting and Power BI (module 4)")
    dw_commands = dw.add_subparsers(dest="dw_command", metavar="dw_command", required=True)
    dw_build = dw_commands.add_parser(
        "build", help="load the star schema from the store, then reconcile (idempotent)"
    )
    dw_check = dw_commands.add_parser("check", help="reconcile the star with the store")
    dw_export = dw_commands.add_parser("export", help="write the star as CSV for Power BI")
    dw_report = dw_commands.add_parser(
        "report", help="build twice, reconcile and write reports/warehouse"
    )
    for command in (dw_build, dw_check, dw_export, dw_report):
        _add_dsn(command)
        command.add_argument(
            "--schema", default="warehouse", help="schema for the star (default: warehouse)"
        )
    for command in (dw_build, dw_report):
        command.add_argument(
            "--oni", type=Path, default=DEFAULT_RAW / "oni.ascii.txt", help="NOAA ONI file"
        )
    dw_export.add_argument(
        "--out", type=Path, default=Path("data/warehouse"), help="folder for the CSV files"
    )
    dw_report.add_argument(
        "--out", type=Path, default=Path("reports/warehouse"), help="report folder"
    )
    dw_build.set_defaults(func=cmd_dw_build)
    dw_check.set_defaults(func=cmd_dw_check)
    dw_export.set_defaults(func=cmd_dw_export)
    dw_report.set_defaults(func=cmd_dw_report)

    live = commands.add_parser("live", help="live alerts from USGS and GDACS (module 2)")
    live_commands = live.add_subparsers(dest="live_command", metavar="live_command", required=True)
    live_fetch = live_commands.add_parser(
        "fetch", help="fetch the feeds and store them (newest version wins)"
    )
    _add_dsn(live_fetch)
    live_fetch.add_argument("--source", choices=["usgs", "gdacs", "all"], default="all")
    live_fetch.add_argument("--feed", default="4.5_week", help="USGS summary feed")
    live_fetch.add_argument("--days", type=int, default=30, help="GDACS: events of the last N days")
    live_fetch.add_argument("--times", type=int, default=1, help="fetch this many rounds")
    live_fetch.add_argument("--every", type=float, default=300, help="seconds between rounds")
    live_fetch.set_defaults(func=cmd_live_fetch)

    live_near = live_commands.add_parser(
        "near", help="recent alerts near Colombian municipalities, with their past events"
    )
    _add_dsn(live_near)
    live_near.add_argument("--km", type=float, default=100, help="distance to a municipality")
    live_near.add_argument("--days", type=int, default=30, help="alerts of the last N days")
    live_near.set_defaults(func=cmd_live_near)
    return parser


def _add_dsn(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dsn",
        help="PostgreSQL connection string (default: the DISASTERAI_DSN environment variable)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
