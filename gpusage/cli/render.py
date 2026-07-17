"""Render report rows for the headless CLI: table (rich), csv, json, md."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict

from rich.console import Console
from rich.table import Table

from gpusage.core.timewin import fmt_duration, fmt_ts
from gpusage.store.reader import GpuReport, JobRow, UserReport


def _hours(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds / 3600:.1f}"


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.0f}%"


def _gib(mib: float | None) -> str:
    return "-" if mib is None else f"{mib / 1024:.1f}"


USER_COLUMNS: list[tuple[str, str]] = [
    # (header, attribute) — csv/json emit raw fields; the table formats them
    ("User", "username"),
    ("GPU-h", "residency_s"),
    ("Util GPU-h", "utilized_s"),
    ("Eff", "efficiency"),
    ("GB-h", "gb_s"),
    ("Avg util", "avg_util_pct"),
    ("Peak util", "peak_util_pct"),
    ("Avg mem GiB", "avg_mem_mib"),
    ("Peak mem GiB", "peak_mem_mib"),
    ("Jobs", "jobs_total"),
    ("Active", "jobs_active"),
    ("Runtime", "runtime_total_s"),
    ("Longest", "longest_job_s"),
]


def render_users(reports: list[UserReport], fmt: str, title: str) -> str:
    if fmt == "json":
        return json.dumps([asdict(r) for r in reports], indent=2)
    if fmt == "csv":
        return _csv([asdict(r) for r in reports])
    rows = [
        [
            r.username,
            _hours(r.residency_s),
            _hours(r.utilized_s),
            "-" if r.efficiency is None else f"{r.efficiency:.0%}",
            f"{r.gb_s / 3600:.0f}",
            _pct(r.avg_util_pct),
            _pct(r.peak_util_pct),
            _gib(r.avg_mem_mib),
            _gib(r.peak_mem_mib),
            str(r.jobs_total),
            str(r.jobs_active),
            fmt_duration(r.runtime_total_s),
            fmt_duration(r.longest_job_s),
        ]
        for r in reports
    ]
    headers = [h for h, _ in USER_COLUMNS]
    if fmt == "md":
        return _markdown(headers, rows)
    return _table(title, headers, rows)


def render_gpus(reports: list[GpuReport], fmt: str, title: str, window_s: float) -> str:
    if fmt == "json":
        return json.dumps([asdict(r) for r in reports], indent=2)
    if fmt == "csv":
        return _csv([asdict(r) for r in reports])
    headers = ["GPU", "Name", "Occupancy", "Avg util", "Peak util", "Avg mem GiB", "Peak mem GiB"]
    rows = [
        [
            f"{g.idx}" + (" (MIG)" if g.is_mig else ""),
            g.name,
            f"{g.occupied_s / window_s:.0%}" if window_s > 0 else "-",
            _pct(g.avg_util_pct),
            _pct(g.peak_util_pct),
            _gib(g.avg_mem_mib),
            _gib(g.peak_mem_mib),
        ]
        for g in reports
    ]
    if fmt == "md":
        return _markdown(headers, rows)
    return _table(title, headers, rows)


def render_jobs(jobs: list[JobRow], fmt: str, title: str) -> str:
    if fmt == "json":
        return json.dumps([asdict(j) for j in jobs], indent=2)
    if fmt == "csv":
        return _csv([asdict(j) for j in jobs])
    headers = ["User", "State", "PID", "Started", "Runtime", "GPUs", "GPU-h", "GB-h",
               "Avg util", "Peak mem GiB", "Command"]
    rows = [
        [
            j.username,
            "run" if j.ended_at is None else (j.end_reason or "done"),
            str(j.leader_pid) if j.ended_at is None else "-",
            fmt_ts(j.started_at),
            fmt_duration(j.runtime_s),
            j.gpus or "-",
            _hours(j.residency_s),
            "-" if j.gb_s is None else f"{j.gb_s / 3600:.1f}",
            _pct(j.avg_util_pct),
            _gib(j.peak_mem_mib),
            j.cmdline[:60],
        ]
        for j in jobs
    ]
    if fmt == "md":
        return _markdown(headers, rows)
    return _table(title, headers, rows)


def _table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    table = Table(title=title)
    for h in headers:
        table.add_column(h, justify="right" if h not in ("User", "Name", "Command", "State",
                                                         "Started") else "left")
    for row in rows:
        table.add_row(*row)
    buf = io.StringIO()
    Console(file=buf, width=200).print(table)
    return buf.getvalue().rstrip()


def _markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _csv(dicts: list[dict]) -> str:
    if not dicts:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dicts[0].keys()))
    writer.writeheader()
    writer.writerows(dicts)
    return buf.getvalue().rstrip()
