"""Single-writer storage owned by the daemon.

Exactly one Store instance exists per daemon (enforced by the daemon's
lockfile); every tick commits one transaction containing raw samples, job
transitions, and rollup deltas together, so a crash never leaves them
inconsistent.
"""

from __future__ import annotations

import gzip
import os
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from gpusage.core.metrics import MetricAccum
from gpusage.core.model import DeviceInfo, DeviceSample, Job, ProcSample
from gpusage.store.schema import MigrationContext, apply_migrations

if TYPE_CHECKING:
    from gpusage.agg.integrator import JobDelta

# Raw per-tick tables: a short-lived cache that rollups and job stats summarize.
RAW_TABLES = ("samples_gpu", "samples_proc")


def _chmod_quiet(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass  # e.g. not the owner; permissions are then the admin's business

_ROLLUP_USER_UPSERT = """
INSERT INTO rollup_user_hour(
    hour_ts, uid, gpu_uuid, residency_s, utilized_s, gb_s,
    util_dt_sum, util_known_dt, mem_dt_sum, dt_sum, occupied_s,
    peak_util_pct, peak_mem_mib, samples)
VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(hour_ts, uid, gpu_uuid) DO UPDATE SET
    residency_s = residency_s + excluded.residency_s,
    utilized_s = utilized_s + excluded.utilized_s,
    gb_s = gb_s + excluded.gb_s,
    util_dt_sum = util_dt_sum + excluded.util_dt_sum,
    util_known_dt = util_known_dt + excluded.util_known_dt,
    mem_dt_sum = mem_dt_sum + excluded.mem_dt_sum,
    dt_sum = dt_sum + excluded.dt_sum,
    occupied_s = occupied_s + excluded.occupied_s,
    peak_util_pct = MAX(peak_util_pct, excluded.peak_util_pct),
    peak_mem_mib = MAX(peak_mem_mib, excluded.peak_mem_mib),
    samples = samples + excluded.samples
"""

_ROLLUP_GPU_UPSERT = """
INSERT INTO rollup_gpu_hour(
    hour_ts, gpu_uuid, occupied_s, util_dt_sum, mem_dt_sum, dt_sum,
    peak_util_pct, peak_mem_mib, samples)
VALUES(?,?,?,?,?,?,?,?,?)
ON CONFLICT(hour_ts, gpu_uuid) DO UPDATE SET
    occupied_s = occupied_s + excluded.occupied_s,
    util_dt_sum = util_dt_sum + excluded.util_dt_sum,
    mem_dt_sum = mem_dt_sum + excluded.mem_dt_sum,
    dt_sum = dt_sum + excluded.dt_sum,
    peak_util_pct = MAX(peak_util_pct, excluded.peak_util_pct),
    peak_mem_mib = MAX(peak_mem_mib, excluded.peak_mem_mib),
    samples = samples + excluded.samples
"""

_JOB_STATS_UPSERT = """
INSERT INTO job_gpu_stats(
    job_id, gpu_uuid, residency_s, utilized_s, gb_s, util_dt_sum, util_known_dt,
    mem_dt_sum, dt_sum, peak_util_pct, peak_mem_mib, samples, last_ts)
VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(job_id, gpu_uuid) DO UPDATE SET
    residency_s = residency_s + excluded.residency_s,
    utilized_s = utilized_s + excluded.utilized_s,
    gb_s = gb_s + excluded.gb_s,
    util_dt_sum = util_dt_sum + excluded.util_dt_sum,
    util_known_dt = util_known_dt + excluded.util_known_dt,
    mem_dt_sum = mem_dt_sum + excluded.mem_dt_sum,
    dt_sum = dt_sum + excluded.dt_sum,
    peak_util_pct = MAX(peak_util_pct, excluded.peak_util_pct),
    peak_mem_mib = MAX(peak_mem_mib, excluded.peak_mem_mib),
    samples = samples + excluded.samples,
    last_ts = MAX(last_ts, excluded.last_ts)
"""


def job_stats_row(job_id: str, gpu_uuid: str, delta: "JobDelta") -> tuple:
    a = delta.acc
    return (job_id, gpu_uuid, a.residency_s, a.utilized_s, a.gb_s, a.util_dt_sum,
            a.util_known_dt, a.mem_dt_sum, a.dt_sum, a.peak_util_pct, a.peak_mem_mib,
            a.samples, delta.last_ts)


class Store:
    def __init__(
        self,
        db_path: Path,
        visibility: str = "open",
        migration_ctx: MigrationContext | None = None,
    ) -> None:
        self.db_path = db_path
        self.visibility = visibility
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if visibility == "open":
            # The daemon runs unprivileged; other users' TUIs must traverse
            # into the data dir regardless of the daemon account's umask.
            _chmod_quiet(db_path.parent, 0o755)
        self.conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
        # Only takes effect on a brand-new file (must precede WAL); existing
        # databases are converted by the v2 migration's VACUUM.
        self.conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.execute("PRAGMA foreign_keys = ON")
        apply_migrations(self.conn, migration_ctx)
        self.fix_permissions()
        self._host_ids: dict[str, int] = {}
        self._known_users: set[int] = set()

    def fix_permissions(self) -> None:
        """Make the database readable by other users' TUIs.

        WAL subtlety: even read-only connections need WRITE access to the
        -shm and -wal files (readers take shared-memory read locks), so in
        open mode those are 0666 while the main db file stays 0644. Called
        at startup and from nightly maintenance (checkpoints can recreate
        the aux files with umask permissions).
        """
        file_mode, aux_mode = (0o644, 0o666) if self.visibility == "open" else (0o640, 0o660)
        _chmod_quiet(self.db_path, file_mode)
        for suffix in ("-wal", "-shm"):
            aux = self.db_path.with_name(self.db_path.name + suffix)
            if aux.exists():
                _chmod_quiet(aux, aux_mode)

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tick_transaction(self):
        """All writes of one sampling tick commit atomically."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # -- meta ---------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # -- dimensions ---------------------------------------------------------

    def ensure_host(self, hostname: str, ts: float) -> int:
        if hostname in self._host_ids:
            return self._host_ids[hostname]
        self.conn.execute(
            "INSERT OR IGNORE INTO hosts(hostname, first_seen) VALUES(?,?)", (hostname, ts)
        )
        host_id = self.conn.execute(
            "SELECT host_id FROM hosts WHERE hostname = ?", (hostname,)
        ).fetchone()[0]
        self._host_ids[hostname] = host_id
        return host_id

    def upsert_gpu(self, dev: DeviceInfo, host_id: int, ts: float) -> None:
        self.conn.execute(
            """INSERT INTO gpus(gpu_uuid, host_id, idx, name, mem_total_mib,
                                is_mig, parent_uuid, first_seen, last_seen)
               VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(gpu_uuid) DO UPDATE SET
                   idx = excluded.idx, name = excluded.name,
                   mem_total_mib = excluded.mem_total_mib,
                   is_mig = excluded.is_mig, parent_uuid = excluded.parent_uuid,
                   last_seen = excluded.last_seen""",
            (dev.uuid, host_id, dev.index, dev.name, dev.mem_total_mib,
             int(dev.is_mig), dev.parent_uuid, ts, ts),
        )

    def ensure_user(self, uid: int, username: str, ts: float) -> None:
        if uid in self._known_users:
            return
        self.conn.execute(
            "INSERT INTO users(uid, username, first_seen) VALUES(?,?,?) "
            "ON CONFLICT(uid) DO UPDATE SET username = excluded.username",
            (uid, username, ts),
        )
        self._known_users.add(uid)

    # -- jobs ---------------------------------------------------------------

    def insert_job(self, job: Job, host_id: int) -> None:
        self.conn.execute(
            """INSERT OR IGNORE INTO jobs(job_id, host_id, uid, leader_pid,
                   starttime_ticks, cmdline, attrib_source, container_id,
                   slurm_job_id, started_at, ended_at, end_reason)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (job.job_id, host_id, job.uid, job.leader_pid, job.starttime_ticks,
             job.cmdline, job.attrib_source, job.container_id, job.slurm_job_id,
             job.started_at, job.ended_at, job.end_reason),
        )

    def open_job(self, job: Job, host_id: int) -> None:
        """Insert a job, or reopen it if it already exists (a deterministic
        job_id means a running job observed again after a daemon restart is
        the same job, not a duplicate)."""
        self.insert_job(job, host_id)
        self.conn.execute(
            "UPDATE jobs SET ended_at = NULL, end_reason = NULL WHERE job_id = ?",
            (job.job_id,),
        )

    def close_job(self, job_id: str, ended_at: float, reason: str) -> None:
        self.conn.execute(
            "UPDATE jobs SET ended_at = ?, end_reason = ? WHERE job_id = ? AND ended_at IS NULL",
            (ended_at, reason, job_id),
        )

    def close_open_jobs(self, reason: str, fallback_ts: float) -> int:
        """Recovery: close every open job at its last-seen sample (or its start)."""
        cur = self.conn.execute(
            """UPDATE jobs SET
                   ended_at = COALESCE(
                       (SELECT MAX(last_ts) FROM job_gpu_stats s WHERE s.job_id = jobs.job_id),
                       MIN(jobs.started_at, ?)),
                   end_reason = ?
               WHERE ended_at IS NULL""",
            (fallback_ts, reason),
        )
        return cur.rowcount

    # -- samples and rollup deltas -------------------------------------------

    def add_device_samples(self, samples: list[DeviceSample]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO samples_gpu(ts, gpu_uuid, util_pct, mem_used_mib, power_w, temp_c,"
            " sm_clock_mhz) VALUES(?,?,?,?,?,?,?)",
            [(s.ts, s.gpu_uuid, s.util_pct, s.mem_used_mib, s.power_w, s.temp_c, s.sm_clock_mhz)
             for s in samples],
        )

    def add_proc_samples(self, samples: list[ProcSample]) -> None:
        self.conn.executemany(
            "INSERT INTO samples_proc(ts, job_id, gpu_uuid, sm_util_pct, mem_used_mib,"
            " util_method, cpu_pct, rss_mib) VALUES(?,?,?,?,?,?,?,?)",
            [(s.ts, s.job_id, s.gpu_uuid, s.sm_util_pct, s.mem_used_mib, s.util_method,
              s.cpu_pct, s.rss_mib) for s in samples],
        )

    def add_user_rollup_delta(
        self, hour_ts: int, uid: int, gpu_uuid: str, acc: MetricAccum, occupied_s: float
    ) -> None:
        self.conn.execute(
            _ROLLUP_USER_UPSERT,
            (hour_ts, uid, gpu_uuid, acc.residency_s, acc.utilized_s, acc.gb_s,
             acc.util_dt_sum, acc.util_known_dt, acc.mem_dt_sum, acc.dt_sum, occupied_s,
             acc.peak_util_pct, acc.peak_mem_mib, acc.samples),
        )

    def add_gpu_rollup_delta(
        self, hour_ts: int, gpu_uuid: str, acc: MetricAccum, occupied_s: float
    ) -> None:
        self.conn.execute(
            _ROLLUP_GPU_UPSERT,
            (hour_ts, gpu_uuid, occupied_s, acc.util_dt_sum, acc.mem_dt_sum, acc.dt_sum,
             acc.peak_util_pct, acc.peak_mem_mib, acc.samples),
        )

    def add_job_delta(self, job_id: str, gpu_uuid: str, delta: "JobDelta") -> None:
        self.conn.execute(_JOB_STATS_UPSERT, job_stats_row(job_id, gpu_uuid, delta))

    def delete_rollups_between(self, lo_hour: int, hi_hour: int) -> None:
        self.conn.execute(
            "DELETE FROM rollup_user_hour WHERE hour_ts >= ? AND hour_ts < ?", (lo_hour, hi_hour)
        )
        self.conn.execute(
            "DELETE FROM rollup_gpu_hour WHERE hour_ts >= ? AND hour_ts < ?", (lo_hour, hi_hour)
        )

    # -- events and maintenance ----------------------------------------------

    def add_event(
        self, ts: float, type_: str, detail: str = "", duration_s: float | None = None
    ) -> None:
        self.conn.execute(
            "INSERT INTO daemon_events(ts, type, detail, duration_s) VALUES(?,?,?,?)",
            (ts, type_, detail, duration_s),
        )

    def last_sample_ts(self) -> float | None:
        row = self.conn.execute("SELECT MAX(ts) FROM samples_gpu").fetchone()
        return row[0]

    def prune_raw_samples(self, before_ts: float) -> tuple[int, int]:
        gpu = self.conn.execute("DELETE FROM samples_gpu WHERE ts < ?", (before_ts,)).rowcount
        proc = self.conn.execute("DELETE FROM samples_proc WHERE ts < ?", (before_ts,)).rowcount
        if gpu or proc:
            # Rebuild uses this to avoid recomputing hours whose raw data is gone.
            self.set_meta("raw_pruned_before", repr(before_ts))
        return gpu, proc

    def incremental_vacuum(self) -> None:
        """Return free pages to the filesystem (auto_vacuum=INCREMENTAL)."""
        # The pragma frees one page per step: it must be stepped to the end.
        self.conn.execute("PRAGMA incremental_vacuum").fetchall()

    def integrity_check(self) -> str:
        return self.conn.execute("PRAGMA integrity_check").fetchone()[0]

    def backup_to(self, dest: Path) -> None:
        """Write a gzip-compressed snapshot to ``dest`` (e.g. usage-DATE.db.gz).

        Raw samples are left out: they are a day-long cache that the rollups
        and job stats already summarize, and they dominate the file size. The
        snapshot is a regular database once gunzipped.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_db = dest.with_name(dest.name + ".tmp-db")
        tmp_gz = dest.with_name(dest.name + ".tmp")
        try:
            target = sqlite3.connect(tmp_db, isolation_level=None)
            try:
                self.conn.backup(target)
                for table in RAW_TABLES:
                    target.execute(f"DELETE FROM {table}")
                target.execute("PRAGMA journal_mode = DELETE")
                target.execute("VACUUM")
            finally:
                target.close()
            with open(tmp_db, "rb") as src, gzip.open(tmp_gz, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp_gz, dest)
        finally:
            for leftover in (tmp_db, tmp_gz):
                leftover.unlink(missing_ok=True)
