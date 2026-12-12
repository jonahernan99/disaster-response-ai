"""Command-line interface: ``disasterai <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from disasterai import __version__

DEFAULT_RAW = Path("data/raw")
DEFAULT_PROCESSED = Path("data/processed")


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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
