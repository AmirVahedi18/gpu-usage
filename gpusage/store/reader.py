"""Shared read-only query layer. The TUI, the CLI, and the restricted-mode API
all go through Reader, so every metric is defined in exactly one place.

Window-edge granularity: aggregate queries read hourly rollups and include the
partial hours at the window edges whole. Presets are relative to "now", so the
only edge effect is up to one hour of extra data at the window start.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from gpusage.core.metrics import hour_of
from gpusage.core.model import ATTRIB_SYSTEM
from gpusage.core.timewin import TimeWindow
from gpusage.store.schema import SCHEMA_VERSION, schema_version


class SchemaMismatch(RuntimeError):
    pass


def open_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.create_function("REGEXP", 2, _regexp, deterministic=True)
    version = schema_version(conn)
    if version != SCHEMA_VERSION:
        conn.close()
        if version < SCHEMA_VERSION:
            raise SchemaMismatch(
                f"{db_path} is in an older format (schema v{version}); it is upgraded "
                "when the daemon restarts — run packaging/migrate.sh on the daemon account"
            )
        raise SchemaMismatch(
            f"{db_path} is schema v{version}, newer than this gpusage "
            f"(v{SCHEMA_VERSION}); upgrade the package"
        )
    return conn


def _regexp(pattern: str, value: str | None) -> bool:
    return value is not None and re.search(pattern, value) is not None


@dataclass(frozen=True)
class UserReport:
    uid: int
    username: str
    residency_s: float
    utilized_s: float
    gb_s: float
    avg_util_pct: float | None
    peak_util_pct: float
    avg_mem_mib: float | None
    peak_mem_mib: float
    occupied_s: float          # wall time with >=1 process on >=1 GPU (summed per GPU)
    efficiency: float | None   # utilized / residency where util was known
    jobs_total: int
    jobs_active: int
    runtime_total_s: float     # job runtimes clipped to the window
    runtime_avg_s: float | None
    longest_job_s: float | None
    longest_job_cmd: str | None
    last_active: float | None  # most recent rollup hour with any residency


@dataclass(frozen=True)
class GpuReport:
    gpu_uuid: str
    idx: int
    name: str
    mem_total_mib: int
    is_mig: bool
    occupied_s: float
    avg_util_pct: float | None
    peak_util_pct: float
    avg_mem_mib: float | None
    peak_mem_mib: float


@dataclass(frozen=True)
class JobRow:
    job_id: str
    uid: int
    username: str
    leader_pid: int
    cmdline: str
    attrib_source: str
    started_at: float
    ended_at: float | None
    end_reason: str | None
    runtime_s: float
    gpus: str  # comma-joined device indices, e.g. "0,1"
    # Per-job totals; None for jobs whose samples were pruned before per-job
    # stats existed (pre-v2 databases).
    residency_s: float | None
    utilized_s: float | None
    avg_util_pct: float | None
    peak_mem_mib: float | None
    gb_s: float | None  # Σ (GiB used × Δt); GB-h = gb_s / 3600


@dataclass(frozen=True)
class LiveProc:
    job_id: str
    uid: int
    username: str
    cmdline: str
    gpu_idx: int
    sm_util_pct: float | None
    mem_used_mib: float
    cpu_pct: float | None
    rss_mib: float | None


@dataclass(frozen=True)
class LiveDevice:
    gpu_uuid: str
    idx: int
    name: str
    mem_total_mib: int
    util_pct: float
    mem_used_mib: float
    temp_c: float | None
    power_w: float | None


class Reader:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    @classmethod
    def open(cls, db_path: Path) -> "Reader":
        return cls(open_readonly(db_path))

    def close(self) -> None:
        self.conn.close()

    # -- window helpers -------------------------------------------------------

    def _hour_bounds(self, window: TimeWindow) -> tuple[int, float]:
        start_hour = 0 if window.start is None else hour_of(window.start)
        return start_hour, window.end

    def first_data_ts(self) -> float | None:
        """When recording began: the first tick that saw any GPU. Raw samples
        are pruned after a day, so they cannot answer this."""
        first = self.conn.execute("SELECT MIN(first_seen) FROM gpus").fetchone()[0]
        if first is None:
            first = self.conn.execute("SELECT MIN(ts) FROM samples_gpu").fetchone()[0]
        return first

    def last_sample_ts(self) -> float | None:
        return self.conn.execute("SELECT MAX(ts) FROM samples_gpu").fetchone()[0]

    # -- reports --------------------------------------------------------------

    def user_reports(
        self, window: TimeWindow, include_system: bool = False
    ) -> list[UserReport]:
        h0, end = self._hour_bounds(window)
        w_start = window.start if window.start is not None else 0.0
        now = window.end

        rollups = {
            r["uid"]: r
            for r in self.conn.execute(
                """SELECT uid,
                          SUM(residency_s) residency_s, SUM(utilized_s) utilized_s,
                          SUM(gb_s) gb_s, SUM(util_dt_sum) util_dt_sum,
                          SUM(util_known_dt) util_known_dt, SUM(mem_dt_sum) mem_dt_sum,
                          SUM(dt_sum) dt_sum, SUM(occupied_s) occupied_s,
                          MAX(peak_util_pct) peak_util_pct, MAX(peak_mem_mib) peak_mem_mib,
                          MAX(CASE WHEN residency_s > 0 THEN hour_ts END) last_active
                   FROM rollup_user_hour
                   WHERE hour_ts >= ? AND hour_ts < ?
                   GROUP BY uid""",
                (h0, end),
            )
        }
        jobstats = {
            r["uid"]: r
            for r in self.conn.execute(
                """SELECT uid, COUNT(*) jobs_total,
                          SUM(ended_at IS NULL) jobs_active,
                          SUM(MIN(COALESCE(ended_at, ?), ?) - MAX(started_at, ?)) runtime_total_s,
                          MAX(COALESCE(ended_at, ?) - started_at) longest_job_s
                   FROM jobs
                   WHERE started_at < ? AND COALESCE(ended_at, ?) >= ?
                     AND (? OR attrib_source != ?)
                   GROUP BY uid""",
                (now, now, w_start, now, end, now, w_start,
                 int(include_system), ATTRIB_SYSTEM),
            )
        }
        usernames = dict(self.conn.execute("SELECT uid, username FROM users"))
        if not include_system:
            system_uids = {
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT uid FROM jobs WHERE attrib_source = ?", (ATTRIB_SYSTEM,)
                )
            }
            # A uid is hidden only if *all* its jobs are system-attributed.
            mixed = {
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT uid FROM jobs WHERE attrib_source != ?", (ATTRIB_SYSTEM,)
                )
            }
            system_uids -= mixed
        else:
            system_uids = set()

        out: list[UserReport] = []
        for uid in sorted(set(rollups) | set(jobstats)):
            if uid in system_uids:
                continue
            r = rollups.get(uid)
            j = jobstats.get(uid)
            jobs_total = j["jobs_total"] if j else 0
            longest_cmd = None
            if j and j["longest_job_s"] is not None:
                row = self.conn.execute(
                    """SELECT cmdline FROM jobs
                       WHERE uid = ? AND started_at < ? AND COALESCE(ended_at, ?) >= ?
                       ORDER BY COALESCE(ended_at, ?) - started_at DESC LIMIT 1""",
                    (uid, end, now, w_start, now),
                ).fetchone()
                longest_cmd = row["cmdline"] if row else None
            util_known = r["util_known_dt"] if r else 0.0
            dt_sum = r["dt_sum"] if r else 0.0
            out.append(
                UserReport(
                    uid=uid,
                    username=usernames.get(uid, f"uid:{uid}"),
                    residency_s=r["residency_s"] if r else 0.0,
                    utilized_s=r["utilized_s"] if r else 0.0,
                    gb_s=r["gb_s"] if r else 0.0,
                    avg_util_pct=(r["util_dt_sum"] / util_known) if r and util_known > 0 else None,
                    peak_util_pct=r["peak_util_pct"] if r else 0.0,
                    avg_mem_mib=(r["mem_dt_sum"] / dt_sum) if r and dt_sum > 0 else None,
                    peak_mem_mib=r["peak_mem_mib"] if r else 0.0,
                    occupied_s=r["occupied_s"] if r else 0.0,
                    efficiency=(r["utilized_s"] / util_known) if r and util_known > 0 else None,
                    jobs_total=jobs_total,
                    jobs_active=int(j["jobs_active"]) if j else 0,
                    runtime_total_s=j["runtime_total_s"] if j else 0.0,
                    runtime_avg_s=(j["runtime_total_s"] / jobs_total) if jobs_total else None,
                    longest_job_s=j["longest_job_s"] if j else None,
                    longest_job_cmd=longest_cmd,
                    last_active=r["last_active"] if r else None,
                )
            )
        return out

    def gpu_reports(self, window: TimeWindow) -> list[GpuReport]:
        h0, end = self._hour_bounds(window)
        rollups = {
            r["gpu_uuid"]: r
            for r in self.conn.execute(
                """SELECT gpu_uuid, SUM(occupied_s) occupied_s,
                          SUM(util_dt_sum) util_dt_sum, SUM(mem_dt_sum) mem_dt_sum,
                          SUM(dt_sum) dt_sum,
                          MAX(peak_util_pct) peak_util_pct, MAX(peak_mem_mib) peak_mem_mib
                   FROM rollup_gpu_hour WHERE hour_ts >= ? AND hour_ts < ?
                   GROUP BY gpu_uuid""",
                (h0, end),
            )
        }
        out = []
        for g in self.conn.execute("SELECT * FROM gpus ORDER BY is_mig, idx"):
            r = rollups.get(g["gpu_uuid"])
            dt = r["dt_sum"] if r else 0.0
            out.append(
                GpuReport(
                    gpu_uuid=g["gpu_uuid"], idx=g["idx"], name=g["name"],
                    mem_total_mib=g["mem_total_mib"], is_mig=bool(g["is_mig"]),
                    occupied_s=r["occupied_s"] if r else 0.0,
                    avg_util_pct=(r["util_dt_sum"] / dt) if r and dt > 0 else None,
                    peak_util_pct=r["peak_util_pct"] if r else 0.0,
                    avg_mem_mib=(r["mem_dt_sum"] / dt) if r and dt > 0 else None,
                    peak_mem_mib=r["peak_mem_mib"] if r else 0.0,
                )
            )
        return out

    # -- jobs -----------------------------------------------------------------

    def jobs(
        self,
        window: TimeWindow,
        username: str | None = None,
        gpu_idx: int | None = None,
        running: bool | None = None,
        cmd_regex: str | None = None,
        include_system: bool = False,
        limit: int = 500,
    ) -> list[JobRow]:
        now = window.end
        w_start = window.start if window.start is not None else 0.0
        clauses = ["j.started_at < ?", "COALESCE(j.ended_at, ?) >= ?"]
        params: list = [window.end, now, w_start]
        if not include_system:
            clauses.append("j.attrib_source != ?")
            params.append(ATTRIB_SYSTEM)
        if username is not None:
            clauses.append("u.username = ?")
            params.append(username)
        if running is True:
            clauses.append("j.ended_at IS NULL")
        elif running is False:
            clauses.append("j.ended_at IS NOT NULL")
        if cmd_regex is not None:
            re.compile(cmd_regex)  # surface bad patterns as an error here
            clauses.append("j.cmdline REGEXP ?")
            params.append(cmd_regex)
        if gpu_idx is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM job_gpu_stats st JOIN gpus g ON g.gpu_uuid = st.gpu_uuid"
                " WHERE st.job_id = j.job_id AND g.idx = ?)"
            )
            params.append(gpu_idx)

        rows = self.conn.execute(
            f"""WITH sel AS (
                    SELECT j.*, u.username FROM jobs j JOIN users u ON u.uid = j.uid
                    WHERE {' AND '.join(clauses)}
                    ORDER BY j.ended_at IS NOT NULL, j.started_at DESC
                    LIMIT ?)
                SELECT sel.*,
                       SUM(st.residency_s) residency_s, SUM(st.utilized_s) utilized_s,
                       SUM(st.util_dt_sum) u_dt, SUM(st.util_known_dt) known_dt,
                       MAX(st.peak_mem_mib) peak_mem_mib, SUM(st.gb_s) gb_s,
                       GROUP_CONCAT(g.idx) gpu_idxs
                FROM sel
                LEFT JOIN job_gpu_stats st ON st.job_id = sel.job_id
                LEFT JOIN gpus g ON g.gpu_uuid = st.gpu_uuid
                GROUP BY sel.job_id
                ORDER BY sel.ended_at IS NOT NULL, sel.started_at DESC""",
            (*params, limit),
        ).fetchall()

        out = []
        for j in rows:
            idxs = sorted({int(i) for i in j["gpu_idxs"].split(",")}) if j["gpu_idxs"] else []
            known_dt = j["known_dt"]
            out.append(
                JobRow(
                    job_id=j["job_id"], uid=j["uid"], username=j["username"],
                    leader_pid=j["leader_pid"],
                    cmdline=j["cmdline"], attrib_source=j["attrib_source"],
                    started_at=j["started_at"], ended_at=j["ended_at"],
                    end_reason=j["end_reason"],
                    runtime_s=(j["ended_at"] or now) - j["started_at"],
                    gpus=",".join(str(i) for i in idxs),
                    residency_s=j["residency_s"],
                    utilized_s=j["utilized_s"],
                    avg_util_pct=(j["u_dt"] / known_dt) if known_dt else None,
                    peak_mem_mib=j["peak_mem_mib"],
                    gb_s=j["gb_s"],
                )
            )
        return out

    # -- live and series -------------------------------------------------------

    def live_snapshot(
        self, max_age_s: float = 15.0
    ) -> tuple[float, list[LiveDevice], list[LiveProc]] | None:
        last = self.last_sample_ts()
        if last is None or time.time() - last > max_age_s:
            return None
        devices = [
            LiveDevice(
                gpu_uuid=r["gpu_uuid"], idx=r["idx"], name=r["name"],
                mem_total_mib=r["mem_total_mib"], util_pct=r["util_pct"],
                mem_used_mib=r["mem_used_mib"], temp_c=r["temp_c"], power_w=r["power_w"],
            )
            for r in self.conn.execute(
                """SELECT s.*, g.idx, g.name, g.mem_total_mib FROM samples_gpu s
                   JOIN gpus g ON g.gpu_uuid = s.gpu_uuid
                   WHERE s.ts = ? ORDER BY g.idx""",
                (last,),
            )
        ]
        procs = [
            LiveProc(
                job_id=r["job_id"], uid=r["uid"], username=r["username"],
                cmdline=r["cmdline"], gpu_idx=r["idx"], sm_util_pct=r["sm_util_pct"],
                mem_used_mib=r["mem_used_mib"], cpu_pct=r["cpu_pct"], rss_mib=r["rss_mib"],
            )
            for r in self.conn.execute(
                """SELECT sp.*, j.uid, j.cmdline, u.username, g.idx FROM samples_proc sp
                   JOIN jobs j ON j.job_id = sp.job_id
                   JOIN users u ON u.uid = j.uid
                   JOIN gpus g ON g.gpu_uuid = sp.gpu_uuid
                   WHERE sp.ts = ? ORDER BY sp.mem_used_mib DESC""",
                (last,),
            )
        ]
        return last, devices, procs

    def gpu_series(
        self, since: float, until: float | None = None
    ) -> dict[str, list[tuple[float, float, float]]]:
        """{gpu_uuid: [(ts, util_pct, mem_used_mib), ...]} for every GPU, in
        time order — one range scan over the (ts, gpu) primary key."""
        until = until if until is not None else time.time()
        out: dict[str, list[tuple[float, float, float]]] = {}
        for ts, uuid, util, mem in self.conn.execute(
            "SELECT ts, gpu_uuid, util_pct, mem_used_mib FROM samples_gpu"
            " WHERE ts >= ? AND ts < ? ORDER BY ts",
            (since, until),
        ):
            out.setdefault(uuid, []).append((ts, util, mem))
        return out

    def user_hour_series(self, uid: int, window: TimeWindow) -> list[tuple[int, float, float]]:
        """(hour_ts, residency_s, utilized_s) per hour — heatmap fuel."""
        h0, end = self._hour_bounds(window)
        return [
            (r["hour_ts"], r["residency_s"], r["utilized_s"])
            for r in self.conn.execute(
                """SELECT hour_ts, SUM(residency_s) residency_s, SUM(utilized_s) utilized_s
                   FROM rollup_user_hour WHERE uid = ? AND hour_ts >= ? AND hour_ts < ?
                   GROUP BY hour_ts ORDER BY hour_ts""",
                (uid, h0, end),
            )
        ]

    # -- health ----------------------------------------------------------------

    def coverage(self, window: TimeWindow) -> float:
        """Fraction of the window actually observed (1.0 = no gaps)."""
        first = self.first_data_ts()
        duration = window.duration_s(first_data_ts=first)
        if duration <= 0:
            return 1.0
        w_start = window.start if window.start is not None else (first or window.end)
        gap_s = 0.0
        for r in self.conn.execute(
            "SELECT ts, duration_s FROM daemon_events WHERE type = 'gap'"
            " AND duration_s IS NOT NULL AND ts + duration_s >= ? AND ts < ?",
            (w_start, window.end),
        ):
            lo = max(r["ts"], w_start)
            hi = min(r["ts"] + r["duration_s"], window.end)
            gap_s += max(0.0, hi - lo)
        return max(0.0, 1.0 - gap_s / duration)

    def last_event(self, type_: str | None = None) -> sqlite3.Row | None:
        if type_ is None:
            return self.conn.execute(
                "SELECT * FROM daemon_events ORDER BY ts DESC LIMIT 1"
            ).fetchone()
        return self.conn.execute(
            "SELECT * FROM daemon_events WHERE type = ? ORDER BY ts DESC LIMIT 1", (type_,)
        ).fetchone()
