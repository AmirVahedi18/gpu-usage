"""Schema v1 -> v2 (compact storage) migration, the `gpusaged migrate`
command, and the compact nightly backups."""

import gzip
import math
import os
import sqlite3
import time

import pytest

from gpusage.agg.integrator import TickIntegrator
from gpusage.core.model import UTIL_PERPROC, ProcSample
from gpusage.store.reader import Reader, SchemaMismatch
from gpusage.store.schema import MIGRATIONS, SCHEMA_VERSION, MigrationContext
from gpusage.store.writer import Store

INTERVAL = 5.0
NOW = time.time()
OLD = NOW - 3 * 86400    # beyond a 1-day raw retention
RECENT = NOW - 3600      # inside it


def make_v1_db(path):
    """A database exactly as the v1 daemon left it: raw samples for two jobs
    (one old, one recent and multi-process), plus rollups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA journal_mode = WAL")
    for stmt in MIGRATIONS[0]:
        conn.execute(stmt)
    conn.execute("PRAGMA user_version = 1")
    conn.execute("INSERT INTO hosts VALUES(1, 'gpu01', ?)", (OLD,))
    conn.execute("INSERT INTO gpus VALUES('GPU-aaa', 1, 0, 'A100', 81920, 0, NULL, ?, ?)",
                 (OLD - 600, NOW))
    conn.execute("INSERT INTO users VALUES(1001, 'alice', ?)", (OLD,))
    for job_id, start in (("old", OLD), ("new", RECENT)):
        conn.execute(
            "INSERT INTO jobs VALUES(?, 1, 1001, 1, 1, 'python train.py', 'bare', NULL, NULL,"
            " ?, NULL, NULL)", (job_id, start))
    samples = []
    for i in range(20):
        samples.append((OLD + i * INTERVAL, "old", 80.0, 1000.0 + i))
        ts = RECENT + i * INTERVAL
        samples.append((ts, "new", 60.0, 2048.0))
        samples.append((ts, "new", 20.0, 512.0))   # a second process of the same job
    samples.append((RECENT + 200 * INTERVAL, "new", 50.0, 2048.0))  # after a long gap
    conn.executemany(
        "INSERT INTO samples_proc VALUES(?, ?, 'GPU-aaa', ?, ?, 'perproc', NULL, NULL)", samples)
    # the daemon samples the device every tick, job or not
    conn.executemany(
        "INSERT INTO samples_gpu VALUES(?, 'GPU-aaa', 50.0, 3000.0, NULL, NULL, NULL)",
        [(ts,) for ts in device_ticks()])
    conn.execute("INSERT INTO rollup_user_hour(hour_ts, uid, gpu_uuid, residency_s)"
                 " VALUES(0, 1001, 'GPU-aaa', 123.0)")
    conn.close()
    return samples


def device_ticks():
    # ends with idle ticks after the last process sample, as on a compute
    # server whose GPUs were idle when the daemon stopped
    return [OLD + i * INTERVAL for i in range(20)] + [RECENT + i * INTERVAL for i in range(211)]


def expected_job_stats(samples):
    """What the live daemon's integrator computed, tick by tick."""
    integrator = TickIntegrator(INTERVAL)
    totals = {}
    for ts in device_ticks():
        entries = [(1001, ProcSample(t, job, "GPU-aaa", u, m, UTIL_PERPROC))
                   for t, job, u, m in samples if t == ts]
        for key, d in integrator.integrate(ts, [], entries).job.items():
            totals.setdefault(key, type(d)()).merge(d)
    return totals


CTX = MigrationContext(sample_interval_s=INTERVAL, gap_factor=2.0, raw_retention_s=86400.0)


class TestV2Migration:
    def test_backfills_job_stats_and_keeps_only_recent_raw(self, tmp_path):
        db = tmp_path / "usage.db"
        samples = make_v1_db(db)
        store = Store(db, migration_ctx=CTX)
        c = store.conn
        assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

        expected = expected_job_stats(samples)
        rows = {r[0]: r[1:] for r in c.execute(
            "SELECT job_id, residency_s, utilized_s, peak_mem_mib, samples, last_ts"
            " FROM job_gpu_stats")}
        assert set(rows) == {"old", "new"}
        for (job_id, _), d in expected.items():
            residency, utilized, peak_mem, n, last_ts = rows[job_id]
            assert math.isclose(residency, d.acc.residency_s)
            assert math.isclose(utilized, d.acc.utilized_s)
            assert (peak_mem, n, last_ts) == (d.acc.peak_mem_mib, d.acc.samples, d.last_ts)
        # two processes x 20 ticks x 5s, plus one nominal interval after the gap
        assert math.isclose(rows["new"][0], 2 * 20 * INTERVAL + INTERVAL)

        # raw: the old job's samples are gone, the recent ones survive
        assert c.execute("SELECT COUNT(*) FROM samples_proc WHERE job_id = 'old'"
                         ).fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM samples_proc WHERE job_id = 'new'"
                         ).fetchone()[0] == 41
        assert c.execute("SELECT MIN(ts) FROM samples_gpu").fetchone()[0] == RECENT
        assert float(store.get_meta("raw_pruned_before")) > OLD
        # rollups are history: untouched
        assert c.execute("SELECT residency_s FROM rollup_user_hour").fetchone()[0] == 123.0
        # compact layout: no secondary indexes on samples_gpu, one on samples_proc
        indexes = {r[0] for r in c.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'index' AND tbl_name LIKE 'samples_%'"
            " AND sql IS NOT NULL")}
        assert indexes == {"idx_samples_proc_ts"}
        assert c.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # incremental
        assert c.execute("PRAGMA freelist_count").fetchone()[0] == 0
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        store.close()

        # "all time" still starts at the first recorded tick, not the oldest raw sample
        r = Reader.open(db)
        assert r.first_data_ts() == OLD - 600
        jobs = {j.job_id: j for j in r.jobs(r_window(), limit=10)}
        assert jobs["old"].residency_s is not None  # survives raw pruning now
        r.close()

    def test_failure_rolls_back_to_v1(self, tmp_path, monkeypatch):
        db = tmp_path / "usage.db"
        make_v1_db(db)

        def boom(self, ts, entries):
            raise RuntimeError("disk on fire")

        monkeypatch.setattr(TickIntegrator, "integrate_jobs", boom)
        with pytest.raises(RuntimeError, match="disk on fire"):
            Store(db, migration_ctx=CTX)
        c = sqlite3.connect(db)
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM samples_proc").fetchone()[0] == 61
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        assert "job_gpu_stats" not in tables

    def test_reader_refuses_old_schema_with_a_hint(self, tmp_path):
        db = tmp_path / "usage.db"
        make_v1_db(db)
        with pytest.raises(SchemaMismatch, match="migrate"):
            Reader.open(db)


def r_window():
    from gpusage.core.timewin import resolve
    return resolve("all")


class TestMigrateCommand:
    def test_backup_cleanup_and_conversion(self, tmp_path, capsys):
        from gpusage.daemon.main import main

        db = tmp_path / "var/usage.db"
        backups = tmp_path / "var/backup"
        backups.mkdir(parents=True)
        make_v1_db(db)
        for day in ("2026-09-01", "2026-09-02"):
            (backups / f"usage-{day}.db").write_bytes(b"old full copy")
        (backups / "usage-2026-09-03.db.gz").write_bytes(b"new compact copy")
        (backups / "notes.txt").write_text("not ours")
        cfg = tmp_path / "gpusage.toml"
        cfg.write_text(
            f'db_path = "{db}"\nbackup_dir = "{backups}"\nlog_file = ""\n'
            f"sample_interval_s = {INTERVAL}\nraw_retention_days = 1\n"
        )
        original = db.read_bytes()

        assert main(["--config", str(cfg), "migrate", "--yes"]) == 0

        names = sorted(p.name for p in backups.iterdir())
        pre = [n for n in names if n.startswith("pre-v2-")]
        assert names == sorted(pre + ["usage-2026-09-03.db.gz", "notes.txt"])
        # the pre-migration copy is the v1 database, byte for byte
        assert gzip.decompress((backups / pre[0]).read_bytes()) == original
        c = sqlite3.connect(db)
        assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert "is now" in capsys.readouterr().out

        # idempotent: a second run has nothing to convert and succeeds
        assert main(["--config", str(cfg), "migrate", "--yes"]) == 0

    def test_refuses_while_daemon_holds_the_lock(self, tmp_path):
        from gpusage.daemon.main import acquire_lock, main

        db = tmp_path / "var/usage.db"
        make_v1_db(db)
        cfg = tmp_path / "gpusage.toml"
        cfg.write_text(f'db_path = "{db}"\nlog_file = ""\n')
        lock = acquire_lock(db)
        try:
            assert main(["--config", str(cfg), "migrate", "--yes"]) == 1
        finally:
            os.close(lock)
        assert sqlite3.connect(db).execute("PRAGMA user_version").fetchone()[0] == 1


class TestCompactBackup:
    def test_backup_is_gzipped_and_leaves_out_raw_samples(self, tmp_path):
        db = tmp_path / "usage.db"
        make_v1_db(db)
        store = Store(db, migration_ctx=CTX)
        dest = tmp_path / "backup/usage-2026-09-21.db.gz"
        store.backup_to(dest)
        store.close()
        assert sorted(p.name for p in dest.parent.iterdir()) == [dest.name]  # no temp files

        restored = tmp_path / "restored.db"
        restored.write_bytes(gzip.decompress(dest.read_bytes()))
        c = sqlite3.connect(restored)
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert c.execute("SELECT COUNT(*) FROM samples_gpu").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM samples_proc").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM job_gpu_stats").fetchone()[0] == 2
        assert c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2
        assert c.execute("SELECT COUNT(*) FROM rollup_user_hour").fetchone()[0] == 1

    def test_rotation_only_touches_dated_nightly_backups(self, tmp_path):
        from gpusage.daemon.main import nightly_backups

        for name in ("usage-2026-09-02.db.gz", "usage-2026-09-01.db", "pre-v2-2026-09-01.db.gz",
                     "usage-2026-09-03.db.gz.tmp", "notes.txt"):
            (tmp_path / name).write_text("x")
        assert [p.name for p in nightly_backups(tmp_path)] == [
            "usage-2026-09-01.db", "usage-2026-09-02.db.gz"]
