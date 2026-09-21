"""gpusage — TUI and headless CLI over the accounting database.

    gpusage                          interactive TUI (default)
    gpusage report [--window 4w]     per-user usage report
    gpusage gpus [--window 4w]       per-GPU summary
    gpusage jobs [--user alice]      job listing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gpusage.config import Config
from gpusage.core.timewin import PRESET_ORDER, resolve
from gpusage.store.reader import Reader, SchemaMismatch

SORT_KEYS = {
    "user": lambda r: r.username.lower(),
    "gpu_hours": lambda r: -r.residency_s,
    "utilized": lambda r: -r.utilized_s,
    "gb_hours": lambda r: -r.gb_s,
    "jobs": lambda r: -r.jobs_total,
    "runtime": lambda r: -r.runtime_total_s,
    "avg_util": lambda r: -(r.avg_util_pct or -1),
    "peak_util": lambda r: -r.peak_util_pct,
    "efficiency": lambda r: -(r.efficiency or -1),
    "recent": lambda r: -(r.last_active or 0),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpusage", description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="config TOML path")
    parser.add_argument("--db", type=Path, default=None, help="database path override")
    parser.add_argument("--refresh", type=float, default=None,
                        help="TUI refresh interval in seconds "
                             "(default: tui_refresh_interval_s, 1.0)")
    sub = parser.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--window", "-w", default="4w",
                       help=f"time window: {', '.join(PRESET_ORDER)} or A..B dates")
        p.add_argument("--format", "-f", choices=["table", "csv", "json", "md"],
                       default="table")
        p.add_argument("--include-system", action="store_true",
                       help="include system accounts (Xorg, ...)")

    rep = sub.add_parser("report", help="per-user usage report")
    common(rep)
    rep.add_argument("--sort", "-s", choices=sorted(SORT_KEYS), default="gpu_hours")

    gpus = sub.add_parser("gpus", help="per-GPU summary")
    common(gpus)

    jobs = sub.add_parser("jobs", help="job listing")
    common(jobs)
    jobs.add_argument("--user", "-u", default=None)
    jobs.add_argument("--gpu", "-g", type=int, default=None, help="GPU index")
    state = jobs.add_mutually_exclusive_group()
    state.add_argument("--running", action="store_true")
    state.add_argument("--finished", action="store_true")
    jobs.add_argument("--cmd", dest="cmd_regex", default=None,
                      help="regex on the command line")
    jobs.add_argument("--limit", type=int, default=100)

    sub.add_parser("tui", help="interactive TUI (default)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config)
    db_path = args.db or cfg.db_path

    if args.cmd in (None, "tui"):
        from dataclasses import replace

        from gpusage.tui.app import GpuSageApp

        if args.refresh is not None:
            if args.refresh <= 0:
                print(f"error: --refresh must be > 0, got {args.refresh}", file=sys.stderr)
                return 1
            cfg = replace(cfg, tui_refresh_interval_s=args.refresh)
        GpuSageApp(db_path=db_path, cfg=cfg).run()
        return 0

    if not db_path.exists():
        print(
            f"error: database not found at {db_path}\n"
            "If the daemon runs under another account, point at its database:\n"
            "  export GPUSAGE_DB=/home/<daemon-account>/.local/share/gpusage/usage.db\n"
            "or put db_path in ~/.config/gpusage/config.toml.",
            file=sys.stderr,
        )
        return 1
    try:
        reader = Reader.open(db_path)
    except SchemaMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        window = resolve(args.window)
        from gpusage.cli import render

        coverage = reader.coverage(window)
        title = f"{window.label} — coverage {coverage:.1%}"
        if args.cmd == "report":
            reports = reader.user_reports(window, include_system=args.include_system)
            reports.sort(key=SORT_KEYS[args.sort])
            print(render.render_users(reports, args.format, f"GPU usage by user — {title}"))
        elif args.cmd == "gpus":
            first = reader.first_data_ts()
            print(render.render_gpus(
                reader.gpu_reports(window), args.format, f"GPU summary — {title}",
                window_s=window.duration_s(first_data_ts=first),
            ))
        elif args.cmd == "jobs":
            running = True if args.running else (False if args.finished else None)
            rows = reader.jobs(
                window, username=args.user, gpu_idx=args.gpu, running=running,
                cmd_regex=args.cmd_regex, include_system=args.include_system,
                limit=args.limit,
            )
            print(render.render_jobs(rows, args.format, f"Jobs — {title}"))
        return 0
    finally:
        reader.close()


if __name__ == "__main__":
    sys.exit(main())
