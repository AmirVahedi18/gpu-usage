"""SQLite schema and forward-only migrations.

PRAGMA user_version tracks the applied migration count. Migrations are
append-only; never edit a shipped migration. A migration is either a list of
DDL statements (run in one transaction) or a function for steps that must
move data; a function manages its own transaction and bumps user_version.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter

log = logging.getLogger("gpusage.store")


@dataclass(frozen=True)
class MigrationContext:
    """Config values that data-moving migrations depend on."""

    sample_interval_s: float = 5.0
    gap_factor: float = 2.0
    raw_retention_s: float = 86400.0


def _v2_compact_storage(conn: sqlite3.Connection, ctx: MigrationContext) -> None:
    """v2 — compact storage.

    - job_gpu_stats: per-(job, gpu) totals maintained by the daemon each tick,
      so job listings no longer scan raw samples (and survive raw pruning).
      Backfilled here by replaying the surviving raw per-process samples.
    - samples_gpu becomes one WITHOUT ROWID B-tree keyed (ts, gpu_uuid); its
      two secondary indexes go away. samples_proc keeps only its ts index.
    - Raw rows older than the retention window are not carried over, which is
      far cheaper than DELETE on a multi-GB table.
    - auto_vacuum=INCREMENTAL + VACUUM, so the file actually shrinks.
    """
    from gpusage.agg.integrator import TickIntegrator  # lazy: schema stays import-light
    from gpusage.core.model import ProcSample

    t_start = time.time()
    keep_from = time.time() - ctx.raw_retention_s
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            """CREATE TABLE job_gpu_stats(
                job_id TEXT NOT NULL,
                gpu_uuid TEXT NOT NULL,
                residency_s REAL NOT NULL DEFAULT 0,
                utilized_s REAL NOT NULL DEFAULT 0,
                gb_s REAL NOT NULL DEFAULT 0,
                util_dt_sum REAL NOT NULL DEFAULT 0,
                util_known_dt REAL NOT NULL DEFAULT 0,
                mem_dt_sum REAL NOT NULL DEFAULT 0,
                dt_sum REAL NOT NULL DEFAULT 0,
                peak_util_pct REAL NOT NULL DEFAULT 0,
                peak_mem_mib REAL NOT NULL DEFAULT 0,
                samples INTEGER NOT NULL DEFAULT 0,
                last_ts REAL NOT NULL,
                PRIMARY KEY(job_id, gpu_uuid)
            ) WITHOUT ROWID"""
        )

        # Backfill job stats: stream raw per-process samples in time order
        # through the same integrator the daemon uses (bounded memory). Ticks
        # with no process samples are replayed too (device samples mark every
        # live tick), since the integrator forgets idle keys tick by tick.
        n_rows = conn.execute("SELECT COUNT(*) FROM samples_proc").fetchone()[0]
        if n_rows:
            log.info("backfilling per-job stats from %d raw process samples ...", n_rows)
        integrator = TickIntegrator(ctx.sample_interval_s, ctx.gap_factor)
        totals: dict = {}
        dev_cur = conn.execute("SELECT DISTINCT ts FROM samples_gpu ORDER BY ts")
        dev_ticks = (r[0] for r in dev_cur)
        next_dev = next(dev_ticks, None)
        proc_rows = conn.execute(
            "SELECT ts, job_id, gpu_uuid, sm_util_pct, mem_used_mib, util_method"
            " FROM samples_proc ORDER BY ts"
        )
        for ts, group in groupby(proc_rows, key=itemgetter(0)):
            while next_dev is not None and next_dev < ts:
                integrator.integrate_jobs(next_dev, [])
                next_dev = next(dev_ticks, None)
            entries = [(0, ProcSample(*row)) for row in group]
            for key, d in integrator.integrate_jobs(ts, entries).items():
                mine = totals.get(key)
                if mine is None:
                    totals[key] = d
                else:
                    mine.merge(d)
        # Device ticks after the last process sample (GPUs idle at the end)
        # are never read; an unfinished cursor keeps samples_gpu locked
        # against the DROP TABLE below ("database table is locked").
        dev_cur.close()
        from gpusage.store.writer import job_stats_row  # lazy: writer imports schema

        conn.executemany(
            """INSERT INTO job_gpu_stats(job_id, gpu_uuid, residency_s, utilized_s, gb_s,
                   util_dt_sum, util_known_dt, mem_dt_sum, dt_sum, peak_util_pct,
                   peak_mem_mib, samples, last_ts)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [job_stats_row(job_id, gpu, d) for (job_id, gpu), d in totals.items()],
        )
        if n_rows:
            log.info("backfilled %d job/gpu stat rows", len(totals))

        # Compact raw tables, carrying over only the retention window.
        old_first = conn.execute("SELECT MIN(ts) FROM samples_gpu").fetchone()[0]
        conn.execute(
            """CREATE TABLE samples_gpu_v2(
                ts REAL NOT NULL,
                gpu_uuid TEXT NOT NULL,
                util_pct REAL NOT NULL,
                mem_used_mib REAL NOT NULL,
                power_w REAL,
                temp_c REAL,
                sm_clock_mhz REAL,
                PRIMARY KEY(ts, gpu_uuid)
            ) WITHOUT ROWID"""
        )
        conn.execute(
            """INSERT OR REPLACE INTO samples_gpu_v2
               SELECT ts, gpu_uuid, util_pct, mem_used_mib, power_w, temp_c, sm_clock_mhz
               FROM samples_gpu WHERE ts >= ?""",
            (keep_from,),
        )
        conn.execute("DROP TABLE samples_gpu")
        conn.execute("ALTER TABLE samples_gpu_v2 RENAME TO samples_gpu")

        conn.execute(
            """CREATE TABLE samples_proc_v2(
                ts REAL NOT NULL,
                job_id TEXT NOT NULL,
                gpu_uuid TEXT NOT NULL,
                sm_util_pct REAL,
                mem_used_mib REAL NOT NULL,
                util_method TEXT NOT NULL,
                cpu_pct REAL,
                rss_mib REAL
            )"""
        )
        conn.execute(
            """INSERT INTO samples_proc_v2
               SELECT ts, job_id, gpu_uuid, sm_util_pct, mem_used_mib, util_method,
                      cpu_pct, rss_mib
               FROM samples_proc WHERE ts >= ? ORDER BY ts""",
            (keep_from,),
        )
        conn.execute("DROP TABLE samples_proc")
        conn.execute("ALTER TABLE samples_proc_v2 RENAME TO samples_proc")
        conn.execute("CREATE INDEX idx_samples_proc_ts ON samples_proc(ts)")

        # Rebuild must not recompute hours whose raw samples are gone.
        if old_first is not None and old_first < keep_from:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('raw_pruned_before', ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (repr(keep_from),),
            )
        conn.execute("PRAGMA user_version = 2")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise

    auto_vacuum = conn.execute("PRAGMA auto_vacuum").fetchone()[0]
    freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
    if auto_vacuum != 2 or freelist > 0:
        if n_rows:
            log.info("compacting the database file (VACUUM) ...")
        conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        conn.execute("VACUUM")
        if conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if n_rows:
        log.info("schema v2 migration done in %.0fs", time.time() - t_start)


MIGRATIONS: list[list[str] | Callable[[sqlite3.Connection, MigrationContext], None]] = [
    # v1 — initial schema
    [
        """CREATE TABLE meta(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )""",
        """CREATE TABLE hosts(
            host_id INTEGER PRIMARY KEY,
            hostname TEXT UNIQUE NOT NULL,
            first_seen REAL NOT NULL
        )""",
        """CREATE TABLE gpus(
            gpu_uuid TEXT PRIMARY KEY,
            host_id INTEGER NOT NULL REFERENCES hosts(host_id),
            idx INTEGER NOT NULL,
            name TEXT NOT NULL,
            mem_total_mib INTEGER NOT NULL,
            is_mig INTEGER NOT NULL DEFAULT 0,
            parent_uuid TEXT,
            first_seen REAL NOT NULL,
            last_seen REAL NOT NULL
        )""",
        """CREATE TABLE users(
            uid INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            first_seen REAL NOT NULL
        )""",
        """CREATE TABLE jobs(
            job_id TEXT PRIMARY KEY,
            host_id INTEGER NOT NULL REFERENCES hosts(host_id),
            uid INTEGER NOT NULL REFERENCES users(uid),
            leader_pid INTEGER NOT NULL,
            starttime_ticks INTEGER NOT NULL,
            cmdline TEXT NOT NULL,
            attrib_source TEXT NOT NULL,
            container_id TEXT,
            slurm_job_id TEXT,
            started_at REAL NOT NULL,
            ended_at REAL,
            end_reason TEXT
        )""",
        "CREATE INDEX idx_jobs_uid_started ON jobs(uid, started_at)",
        "CREATE INDEX idx_jobs_started ON jobs(started_at)",
        "CREATE INDEX idx_jobs_open ON jobs(ended_at) WHERE ended_at IS NULL",
        """CREATE TABLE samples_gpu(
            ts REAL NOT NULL,
            gpu_uuid TEXT NOT NULL,
            util_pct REAL NOT NULL,
            mem_used_mib REAL NOT NULL,
            power_w REAL,
            temp_c REAL,
            sm_clock_mhz REAL
        )""",
        "CREATE INDEX idx_samples_gpu_dev_ts ON samples_gpu(gpu_uuid, ts)",
        "CREATE INDEX idx_samples_gpu_ts ON samples_gpu(ts)",
        """CREATE TABLE samples_proc(
            ts REAL NOT NULL,
            job_id TEXT NOT NULL,
            gpu_uuid TEXT NOT NULL,
            sm_util_pct REAL,
            mem_used_mib REAL NOT NULL,
            util_method TEXT NOT NULL,
            cpu_pct REAL,
            rss_mib REAL
        )""",
        "CREATE INDEX idx_samples_proc_job_ts ON samples_proc(job_id, ts)",
        "CREATE INDEX idx_samples_proc_ts ON samples_proc(ts)",
        # Per (user, gpu, hour) rollup. Every column is additive across
        # upserts except the peaks, which merge as MAX; that is what makes
        # per-tick delta flushing crash-safe and rebuild idempotent.
        """CREATE TABLE rollup_user_hour(
            hour_ts INTEGER NOT NULL,
            uid INTEGER NOT NULL,
            gpu_uuid TEXT NOT NULL,
            residency_s REAL NOT NULL DEFAULT 0,
            utilized_s REAL NOT NULL DEFAULT 0,
            gb_s REAL NOT NULL DEFAULT 0,
            util_dt_sum REAL NOT NULL DEFAULT 0,
            util_known_dt REAL NOT NULL DEFAULT 0,
            mem_dt_sum REAL NOT NULL DEFAULT 0,
            dt_sum REAL NOT NULL DEFAULT 0,
            occupied_s REAL NOT NULL DEFAULT 0,
            peak_util_pct REAL NOT NULL DEFAULT 0,
            peak_mem_mib REAL NOT NULL DEFAULT 0,
            samples INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(hour_ts, uid, gpu_uuid)
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_rollup_user ON rollup_user_hour(uid, hour_ts)",
        """CREATE TABLE rollup_gpu_hour(
            hour_ts INTEGER NOT NULL,
            gpu_uuid TEXT NOT NULL,
            occupied_s REAL NOT NULL DEFAULT 0,
            util_dt_sum REAL NOT NULL DEFAULT 0,
            mem_dt_sum REAL NOT NULL DEFAULT 0,
            dt_sum REAL NOT NULL DEFAULT 0,
            peak_util_pct REAL NOT NULL DEFAULT 0,
            peak_mem_mib REAL NOT NULL DEFAULT 0,
            samples INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(hour_ts, gpu_uuid)
        ) WITHOUT ROWID""",
        """CREATE TABLE daemon_events(
            ts REAL NOT NULL,
            type TEXT NOT NULL,
            detail TEXT,
            duration_s REAL
        )""",
        "CREATE INDEX idx_events_ts ON daemon_events(ts)",
    ],
    # v2 — compact storage: per-job stats, lean raw tables, incremental vacuum
    _v2_compact_storage,
]

SCHEMA_VERSION = len(MIGRATIONS)


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def apply_migrations(conn: sqlite3.Connection, ctx: MigrationContext | None = None) -> None:
    ctx = ctx or MigrationContext()
    current = schema_version(conn)
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema v{current} is newer than this gpusage (v{SCHEMA_VERSION}); "
            "upgrade the package"
        )
    for version in range(current, SCHEMA_VERSION):
        step = MIGRATIONS[version]
        if callable(step):
            step(conn, ctx)
            continue
        conn.execute("BEGIN IMMEDIATE")  # one transaction per migration
        try:
            for stmt in step:
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {version + 1}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
