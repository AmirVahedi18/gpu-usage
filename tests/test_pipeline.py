"""End-to-end: FakeNvml + fake /proc -> collector -> sessionizer -> integrator
-> store, i.e. exactly what the daemon runs each tick."""

import math

import pytest

from gpusage.agg.integrator import TickIntegrator
from gpusage.agg.rollup import rebuild_range
from gpusage.attrib.base import default_chain
from gpusage.collect.collector import Collector
from gpusage.collect.nvml import FakeDevice, FakeNvml, FakeProc
from gpusage.core.model import DeviceInfo
from gpusage.core.timewin import TimeWindow
from gpusage.daemon.pipeline import Pipeline
from gpusage.session.sessionizer import Sessionizer, mask_cmdline
from gpusage.store.writer import Store
from tests.test_store import make_reader

HOUR = 3600
T0 = 1_750_003_200  # hour-aligned
INTERVAL = 5.0

GPU0 = DeviceInfo("GPU-aaa", 0, "A100", 81920)
GPU1 = DeviceInfo("GPU-bbb", 1, "A100", 81920)


@pytest.fixture
def world(tmp_path, fake_proc):
    """A little lab: alice trains on GPU0, bob evals on GPU1."""
    fake_proc.add(1000, uid=1001, pgid=1000, starttime=100,
                  cmdline="python train.py --model llama")
    fake_proc.add(1001, uid=1001, pgid=1000, ppid=1000, starttime=110,
                  cmdline="python train.py --model llama")  # dataloader worker
    fake_proc.add(2000, uid=1002, pgid=2000, starttime=200, cmdline="python eval.py")

    nvml = FakeNvml([
        FakeDevice(GPU0, util_pct=80.0, procs=[
            FakeProc(1000, mem_used_mib=40960.0, sm_util_pct=70.0),
            FakeProc(1001, mem_used_mib=2048.0, sm_util_pct=10.0),
        ]),
        FakeDevice(GPU1, util_pct=30.0, procs=[
            FakeProc(2000, mem_used_mib=10240.0, sm_util_pct=30.0),
        ]),
    ])
    store = Store(tmp_path / "usage.db")
    pipeline = make_pipeline(store, nvml, fake_proc)
    return store, nvml, pipeline, fake_proc


def make_pipeline(store, nvml, fake_proc) -> Pipeline:
    from gpusage.collect.procfs import ProcFS

    procfs = ProcFS(root=fake_proc.root)
    return Pipeline(
        store=store,
        collector=Collector(nvml),
        sessionizer=Sessionizer(procfs, default_chain()),
        integrator=TickIntegrator(INTERVAL),
        hostname="gpu01",
    )


def run_ticks(pipeline, start, n):
    for i in range(n):
        pipeline.run_tick(start + i * INTERVAL)


class TestPipeline:
    def test_jobs_created_and_grouped_by_pgid(self, world):
        store, _, pipeline, _ = world
        run_ticks(pipeline, T0, 3)
        jobs = store.conn.execute(
            "SELECT uid, leader_pid, cmdline, ended_at FROM jobs ORDER BY uid"
        ).fetchall()
        # alice's trainer + worker are ONE job (shared pgid); bob has his own
        assert len(jobs) == 2
        assert jobs[0][0] == 1001 and jobs[0][1] == 1000
        assert jobs[1][0] == 1002
        assert all(j[3] is None for j in jobs)  # both still running

    def test_rollups_integrate_residency_and_utilization(self, world):
        store, _, pipeline, _ = world
        n = 12
        run_ticks(pipeline, T0, n)
        r = make_reader(store)
        window = TimeWindow(start=T0 - 1, end=T0 + n * INTERVAL, label="w")
        reports = {u.username: u for u in r.user_reports(window)}
        alice, bob = reports["uid1001"], reports["uid1002"]
        # two processes x 12 ticks x 5s
        assert math.isclose(alice.residency_s, 2 * n * INTERVAL)
        # occupancy counts wall time once, not per process
        assert math.isclose(alice.occupied_s, n * INTERVAL)
        assert math.isclose(alice.utilized_s, (0.70 + 0.10) * n * INTERVAL)
        assert math.isclose(alice.gb_s, (40.0 + 2.0) * n * INTERVAL)
        assert alice.peak_mem_mib == 40960.0
        assert math.isclose(bob.utilized_s, 0.30 * n * INTERVAL)
        assert bob.jobs_total == 1 and bob.jobs_active == 1

    def test_gpu_rollups_and_occupancy(self, world):
        store, nvml, pipeline, _ = world
        nvml._devices["GPU-bbb"].procs = []  # GPU1 idle from the start
        n = 12
        run_ticks(pipeline, T0, n)
        r = make_reader(store)
        window = TimeWindow(start=T0 - 1, end=T0 + n * INTERVAL, label="w")
        gpus = {g.idx: g for g in r.gpu_reports(window)}
        assert math.isclose(gpus[0].occupied_s, n * INTERVAL)
        assert gpus[1].occupied_s == 0.0
        assert math.isclose(gpus[0].avg_util_pct, 80.0)

    def test_job_closes_after_grace_and_records_end(self, world):
        store, nvml, pipeline, fake_proc = world
        run_ticks(pipeline, T0, 3)
        last_seen = T0 + 2 * INTERVAL
        nvml._devices["GPU-bbb"].procs = []  # bob's process exits
        fake_proc.remove(2000)
        run_ticks(pipeline, T0 + 3 * INTERVAL, 3)
        ended_at, reason = store.conn.execute(
            "SELECT ended_at, end_reason FROM jobs WHERE uid = 1002"
        ).fetchone()
        assert reason == "exited"
        assert ended_at == last_seen

    def test_restart_reopens_same_job(self, world):
        store, nvml, pipeline, fake_proc = world
        run_ticks(pipeline, T0, 3)
        job_ids = {r[0] for r in store.conn.execute("SELECT job_id FROM jobs")}

        # daemon "crashes": recovery closes open jobs as lost...
        store.close_open_jobs("lost", fallback_ts=T0 + 100)
        # ...and a fresh pipeline (new sessionizer state) observes again
        pipeline2 = make_pipeline(store, nvml, fake_proc)
        run_ticks(pipeline2, T0 + 60, 2)

        rows = store.conn.execute("SELECT job_id, ended_at FROM jobs").fetchall()
        assert {r[0] for r in rows} == job_ids  # no duplicates
        assert all(r[1] is None for r in rows)  # reopened, running again

    def test_pid_reuse_creates_new_job(self, world):
        store, nvml, pipeline, fake_proc = world
        run_ticks(pipeline, T0, 2)
        fake_proc.remove(2000)
        fake_proc.add(2000, uid=1002, pgid=2000, starttime=9999,
                      cmdline="python other.py")  # same pid, new process
        run_ticks(pipeline, T0 + 2 * INTERVAL, 3)
        count = store.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE uid = 1002"
        ).fetchone()[0]
        assert count == 2

    def test_cpu_pct_from_tick_deltas(self, world):
        store, _, pipeline, fake_proc = world
        pipeline.run_tick(T0)
        fake_proc.set_cpu_ticks(1000, 250)  # 250 ticks over 5s @100Hz = 50%
        pipeline.run_tick(T0 + INTERVAL)
        cpu = store.conn.execute(
            "SELECT sp.cpu_pct FROM samples_proc sp JOIN jobs j USING(job_id)"
            " WHERE j.leader_pid = 1000 AND sp.ts = ?",
            (T0 + INTERVAL,),
        ).fetchone()[0]
        assert math.isclose(cpu, 50.0)

    def test_rebuild_matches_live_rollups(self, world):
        store, nvml, pipeline, fake_proc = world
        run_ticks(pipeline, T0, 20)
        nvml._devices["GPU-bbb"].procs = []
        fake_proc.remove(2000)
        run_ticks(pipeline, T0 + 20 * INTERVAL, 10)

        live_user = store.conn.execute(
            "SELECT * FROM rollup_user_hour ORDER BY hour_ts, uid, gpu_uuid"
        ).fetchall()
        live_gpu = store.conn.execute(
            "SELECT * FROM rollup_gpu_hour ORDER BY hour_ts, gpu_uuid"
        ).fetchall()

        rebuild_range(store, T0, T0 + 30 * INTERVAL, INTERVAL)

        rebuilt_user = store.conn.execute(
            "SELECT * FROM rollup_user_hour ORDER BY hour_ts, uid, gpu_uuid"
        ).fetchall()
        rebuilt_gpu = store.conn.execute(
            "SELECT * FROM rollup_gpu_hour ORDER BY hour_ts, gpu_uuid"
        ).fetchall()

        assert len(live_user) == len(rebuilt_user)
        for a, b in zip(live_user, rebuilt_user):
            assert a[:3] == b[:3]
            assert a[3:] == pytest.approx(b[3:])
        for a, b in zip(live_gpu, rebuilt_gpu):
            assert a[:2] == b[:2]
            assert a[2:] == pytest.approx(b[2:])

    def test_rebuild_matches_live_job_stats(self, world):
        store, nvml, pipeline, fake_proc = world
        run_ticks(pipeline, T0, 20)
        nvml._devices["GPU-bbb"].procs = []
        fake_proc.remove(2000)
        run_ticks(pipeline, T0 + 20 * INTERVAL, 10)
        query = "SELECT * FROM job_gpu_stats ORDER BY job_id, gpu_uuid"
        live = store.conn.execute(query).fetchall()
        store.conn.execute("UPDATE job_gpu_stats SET residency_s = 0")  # corrupt them

        rebuild_range(store, T0, T0 + 30 * INTERVAL, INTERVAL)

        rebuilt = store.conn.execute(query).fetchall()
        assert len(live) == len(rebuilt) == 2
        for a, b in zip(live, rebuilt):
            assert a[:2] == b[:2]
            assert a[2:] == pytest.approx(b[2:])

    def test_job_stats_add_up_to_user_rollups(self, world):
        store, _, pipeline, _ = world
        run_ticks(pipeline, T0 + HOUR - 30, 20)  # straddles an hour boundary
        per_user_jobs = dict(store.conn.execute(
            """SELECT j.uid, SUM(s.residency_s) FROM job_gpu_stats s
               JOIN jobs j USING(job_id) GROUP BY j.uid"""))
        per_user_rollups = dict(store.conn.execute(
            "SELECT uid, SUM(residency_s) FROM rollup_user_hour GROUP BY uid"))
        assert per_user_jobs == pytest.approx(per_user_rollups)
        assert per_user_jobs[1001] == pytest.approx(2 * 20 * INTERVAL)  # two processes

    def test_rebuild_never_wipes_hours_whose_raw_samples_are_pruned(self, world):
        store, _, pipeline, _ = world
        run_ticks(pipeline, T0, 3 * HOUR // int(INTERVAL))  # three full hours
        before = store.conn.execute(
            "SELECT hour_ts, SUM(residency_s) FROM rollup_user_hour GROUP BY hour_ts"
        ).fetchall()
        assert len(before) == 4  # the first tick's interval reaches into the prior hour
        # raw retention dropped the first 90 minutes
        with store.tick_transaction():
            store.prune_raw_samples(T0 + 1.5 * HOUR)

        done = rebuild_range(store, T0, T0 + 3 * HOUR, INTERVAL)

        assert done == (T0 + 2 * HOUR, T0 + 3 * HOUR)  # only the fully covered hour
        after = store.conn.execute(
            "SELECT hour_ts, SUM(residency_s) FROM rollup_user_hour GROUP BY hour_ts"
        ).fetchall()
        assert [h for h, _ in after] == [h for h, _ in before]
        for (_, a), (_, b) in zip(before, after):
            assert a == pytest.approx(b)
        assert rebuild_range(store, T0, T0 + 1.5 * HOUR, INTERVAL) is None


class TestMaskCmdline:
    def test_masks_secrets(self):
        patterns = (r"(?i)\b(token|api[_-]?key)=\S+", r"\bhf_[A-Za-z0-9]{20,}\b")
        cmd = "python x.py --token=abc123 --key hf_ABCDEFGHIJKLMNOPQRSTUV"
        masked = mask_cmdline(cmd, patterns, 512)
        assert "abc123" not in masked
        assert "hf_ABCDEFGHIJKLMNOPQRSTUV" not in masked

    def test_truncates(self):
        assert len(mask_cmdline("x" * 1000, (), 100)) == 100
