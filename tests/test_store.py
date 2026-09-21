import math

import pytest

from gpusage.agg.integrator import JobDelta, TickIntegrator
from gpusage.core.metrics import MetricAccum
from gpusage.core.model import DeviceInfo, DeviceSample, Job, ProcSample, UTIL_PERPROC
from gpusage.core.timewin import TimeWindow
from gpusage.store.reader import Reader
from gpusage.store.schema import SCHEMA_VERSION, apply_migrations
from gpusage.store.writer import Store

HOUR = 3600
T0 = 1_750_000_000 // HOUR * HOUR  # aligned to an hour for predictable buckets


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "usage.db")
    yield s
    s.close()


def make_reader(store) -> Reader:
    # Reuse the writer connection in tests (row factory differs) by reopening.
    import sqlite3

    path = store.conn.execute("PRAGMA database_list").fetchone()[2]
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    import re

    conn.create_function("REGEXP", 2, lambda p, v: v is not None and re.search(p, v) is not None)
    return Reader(conn)


def job_delta(last_ts, *segments) -> JobDelta:
    """segments: (dt, util_pct, mem_mib) tuples."""
    d = JobDelta(last_ts=last_ts)
    for dt, util, mem in segments:
        d.acc.add_segment(dt, util, mem)
    return d


def seed_dimensions(store):
    host = store.ensure_host("gpu01", T0)
    store.upsert_gpu(DeviceInfo("GPU-aaa", 0, "A100", 81920), host, T0)
    store.upsert_gpu(DeviceInfo("GPU-bbb", 1, "A100", 81920), host, T0)
    store.ensure_user(1001, "alice", T0)
    store.ensure_user(1002, "bob", T0)
    return host


class TestSchema:
    def test_migrations_idempotent(self, store):
        apply_migrations(store.conn)  # second run: no-op
        assert store.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    def test_newer_db_rejected(self, store):
        store.conn.execute("PRAGMA user_version = 99")
        with pytest.raises(RuntimeError, match="newer"):
            apply_migrations(store.conn)


class TestRollupUpsert:
    def test_deltas_add_and_peaks_max(self, store):
        seed_dimensions(store)
        a1 = MetricAccum()
        a1.add_segment(5.0, 40.0, 1000.0)
        a2 = MetricAccum()
        a2.add_segment(5.0, 80.0, 500.0)
        with store.tick_transaction():
            store.add_user_rollup_delta(T0, 1001, "GPU-aaa", a1, occupied_s=5.0)
        with store.tick_transaction():
            store.add_user_rollup_delta(T0, 1001, "GPU-aaa", a2, occupied_s=5.0)
        row = store.conn.execute("SELECT * FROM rollup_user_hour").fetchone()
        (_, _, _, residency, utilized, gb_s, util_dt, known_dt,
         mem_dt, dt, occupied, peak_util, peak_mem, samples) = row
        assert residency == 10.0
        assert math.isclose(utilized, 0.4 * 5 + 0.8 * 5)
        assert peak_util == 80.0
        assert peak_mem == 1000.0
        assert occupied == 10.0
        assert samples == 2

    def test_tick_transaction_rolls_back_on_error(self, store):
        seed_dimensions(store)
        with pytest.raises(RuntimeError):
            with store.tick_transaction():
                store.add_device_samples([DeviceSample(T0, "GPU-aaa", 50.0, 100.0)])
                raise RuntimeError("boom")
        assert store.conn.execute("SELECT COUNT(*) FROM samples_gpu").fetchone()[0] == 0


class TestJobs:
    def test_close_open_jobs_uses_last_sample(self, store):
        host = seed_dimensions(store)
        job = Job("j1", 1001, "alice", 4242, 100, "python train.py", "bare", started_at=T0)
        store.insert_job(job, host)
        store.add_job_delta("j1", "GPU-aaa", job_delta(T0 + 20, (5.0, 90.0, 4096.0)))
        store.add_job_delta("j1", "GPU-bbb", job_delta(T0 + 30, (5.0, 90.0, 4096.0)))
        store.add_job_delta("j1", "GPU-aaa", job_delta(T0 + 25, (5.0, 90.0, 4096.0)))
        closed = store.close_open_jobs("lost", fallback_ts=T0 + 999)
        assert closed == 1
        ended_at, reason = store.conn.execute(
            "SELECT ended_at, end_reason FROM jobs WHERE job_id = 'j1'"
        ).fetchone()
        assert ended_at == T0 + 30
        assert reason == "lost"

    def test_close_open_jobs_without_samples_falls_back_to_start(self, store):
        host = seed_dimensions(store)
        store.insert_job(Job("j2", 1001, "alice", 1, 1, "x", "bare", started_at=T0), host)
        store.close_open_jobs("lost", fallback_ts=T0 + 999)
        ended_at = store.conn.execute("SELECT ended_at FROM jobs").fetchone()[0]
        assert ended_at == T0  # never later than it started, never invented


class TestReader:
    def test_user_report_from_rollups_and_jobs(self, store):
        host = seed_dimensions(store)
        acc = MetricAccum()
        acc.add_segment(3600.0, 50.0, 40960.0)  # 1h at 50% util, 40 GiB
        with store.tick_transaction():
            store.add_user_rollup_delta(T0, 1001, "GPU-aaa", acc, occupied_s=3600.0)
            store.insert_job(
                Job("j1", 1001, "alice", 1, 1, "python train.py", "bare",
                    started_at=T0, ended_at=T0 + 3600, end_reason="exited"),
                host,
            )
        r = make_reader(store)
        window = TimeWindow(start=T0 - 10, end=T0 + 7200, label="test")
        reports = r.user_reports(window)
        assert len(reports) == 1
        rep = reports[0]
        assert rep.username == "alice"
        assert rep.residency_s == 3600.0
        assert math.isclose(rep.utilized_s, 1800.0)
        assert math.isclose(rep.avg_util_pct, 50.0)
        assert math.isclose(rep.gb_s, 40.0 * 3600.0)
        assert math.isclose(rep.efficiency, 0.5)
        assert rep.jobs_total == 1
        assert rep.jobs_active == 0
        assert rep.longest_job_s == 3600.0
        assert rep.longest_job_cmd == "python train.py"

    def test_window_excludes_out_of_range_hours(self, store):
        seed_dimensions(store)
        acc = MetricAccum()
        acc.add_segment(100.0, 10.0, 100.0)
        with store.tick_transaction():
            store.add_user_rollup_delta(T0, 1001, "GPU-aaa", acc, occupied_s=100.0)
        r = make_reader(store)
        later = TimeWindow(start=T0 + 2 * HOUR, end=T0 + 3 * HOUR, label="later")
        assert r.user_reports(later) == []

    def test_jobs_filters_and_sample_aggregates(self, store):
        host = seed_dimensions(store)
        with store.tick_transaction():
            store.insert_job(
                Job("j1", 1001, "alice", 1, 1, "python train.py --model llama", "bare",
                    started_at=T0),
                host,
            )
            store.insert_job(
                Job("j2", 1002, "bob", 2, 2, "python eval.py", "bare",
                    started_at=T0, ended_at=T0 + 60, end_reason="exited"),
                host,
            )
            integrator = TickIntegrator(5.0)
            for s in (ProcSample(T0 + 5, "j1", "GPU-aaa", 100.0, 2048.0, UTIL_PERPROC),
                      ProcSample(T0 + 10, "j1", "GPU-aaa", 50.0, 4096.0, UTIL_PERPROC)):
                for (job_id, gpu), d in integrator.integrate(s.ts, [], [(1001, s)]).job.items():
                    store.add_job_delta(job_id, gpu, d)
        r = make_reader(store)
        window = TimeWindow(start=T0 - 10, end=T0 + 7200, label="test")

        running = r.jobs(window, running=True)
        assert [j.job_id for j in running] == ["j1"]
        j1 = running[0]
        assert j1.gpus == "0"
        # first sample: nominal 5s; second: capped gap 5s
        assert math.isclose(j1.residency_s, 10.0)
        assert math.isclose(j1.avg_util_pct, 75.0)
        assert j1.peak_mem_mib == 4096.0

        assert [j.username for j in r.jobs(window, cmd_regex="llama")] == ["alice"]
        assert [j.job_id for j in r.jobs(window, username="bob")] == ["j2"]
        assert r.jobs(window, username="bob")[0].residency_s is None  # no per-job stats
        assert [j.job_id for j in r.jobs(window, gpu_idx=0)] == ["j1"]
        assert r.jobs(window, gpu_idx=1) == []

    def test_job_stats_upsert_adds_and_keeps_peaks(self, store):
        seed_dimensions(store)
        store.add_job_delta("j1", "GPU-aaa", job_delta(T0 + 5, (5.0, 80.0, 1000.0)))
        store.add_job_delta("j1", "GPU-aaa", job_delta(T0 + 10, (5.0, 40.0, 3000.0)))
        residency, utilized, peak_util, peak_mem, samples, last_ts = store.conn.execute(
            "SELECT residency_s, utilized_s, peak_util_pct, peak_mem_mib, samples, last_ts"
            " FROM job_gpu_stats"
        ).fetchone()
        assert residency == 10.0
        assert math.isclose(utilized, 0.8 * 5 + 0.4 * 5)
        assert (peak_util, peak_mem, samples, last_ts) == (80.0, 3000.0, 2, T0 + 10)

    def test_coverage_with_gap(self, store):
        seed_dimensions(store)
        store.add_device_samples([DeviceSample(T0, "GPU-aaa", 0.0, 0.0)])
        store.add_event(T0 + 100, "gap", "daemon down", duration_s=100.0)
        r = make_reader(store)
        window = TimeWindow(start=T0, end=T0 + 1000, label="w")
        assert math.isclose(r.coverage(window), 0.9)

    def test_live_snapshot_staleness(self, store):
        seed_dimensions(store)
        store.add_device_samples([DeviceSample(T0, "GPU-aaa", 50.0, 100.0)])
        r = make_reader(store)
        assert r.live_snapshot(max_age_s=15.0) is None  # T0 is long past
