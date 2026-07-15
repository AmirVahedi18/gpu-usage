"""SQLite schema and forward-only migrations.

PRAGMA user_version tracks the applied migration count. Migrations are
append-only lists of DDL; never edit a shipped migration.
"""

from __future__ import annotations

import sqlite3

MIGRATIONS: list[list[str]] = [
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
]

SCHEMA_VERSION = len(MIGRATIONS)


def apply_migrations(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema v{current} is newer than this gpusage (v{SCHEMA_VERSION}); "
            "upgrade the package"
        )
    for version in range(current, SCHEMA_VERSION):
        with conn:  # one transaction per migration
            for stmt in MIGRATIONS[version]:
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {version + 1}")
