"""gpusaged — the sampling daemon.

Runs fully unprivileged: start it from the daemon account's crontab
(@reboot plus a */5 retry line; see packaging/setup-boot.sh). The exclusive
flock makes starts idempotent, so the retry line doubles as crash recovery.

Crash-only: every tick is one committed transaction; there is no state that
needs a graceful shutdown. Startup recovery closes jobs orphaned by downtime
(they reopen on their next sample if still running) and records a coverage
gap. SIGTERM just stops the loop.

Subcommands:
    run       the daemon loop (default; --fake simulates GPUs for dev/demo)
    rebuild   recompute rollups from raw samples for a time range
    migrate   one-time upgrade of an existing database to the compact format
              (see packaging/migrate.sh, which also stops/starts the daemon)
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import logging
import os
import re
import shutil
import signal
import sqlite3
import sys
import time
from datetime import date, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from gpusage import __version__
from gpusage.agg.integrator import TickIntegrator
from gpusage.agg.rollup import prune_raw, rebuild_range
from gpusage.attrib.base import default_chain
from gpusage.collect.collector import Collector
from gpusage.collect.nvml import NvmlUnavailable, RealNvml
from gpusage.collect.procfs import ProcFS
from gpusage.config import Config
from gpusage.core.metrics import hour_of
from gpusage.core.model import END_LOST
from gpusage.core.timewin import resolve
from gpusage.daemon.pipeline import Pipeline
from gpusage.session.sessionizer import Sessionizer
from gpusage.store.schema import SCHEMA_VERSION, MigrationContext, schema_version
from gpusage.store.writer import Store

log = logging.getLogger("gpusaged")

# Raw samples are pruned in small, frequent batches so no single DELETE stalls
# a tick; the bulky nightly work is integrity check + compact backup.
PRUNE_INTERVAL_S = 60.0
BACKUPS_KEPT = 7
# Nightly backups: usage-YYYY-MM-DD.db.gz (compact) or .db (pre-v2, full copy).
_BACKUP_RE = re.compile(r"^usage-\d{4}-\d{2}-\d{2}\.db(\.gz)?$")


def migration_ctx(cfg: Config) -> MigrationContext:
    return MigrationContext(
        sample_interval_s=cfg.sample_interval_s,
        gap_factor=cfg.gap_factor,
        raw_retention_s=cfg.raw_retention_days * 86400.0,
    )


def open_store(cfg: Config) -> Store:
    return Store(cfg.db_path, cfg.visibility, migration_ctx(cfg))


def nightly_backups(backup_dir: Path) -> list[Path]:
    """Dated nightly backups, oldest first (the date prefix sorts by name)."""
    if not backup_dir.is_dir():
        return []
    return sorted(p for p in backup_dir.iterdir() if _BACKUP_RE.match(p.name))


def setup_logging(cfg: Config, verbose: bool) -> None:
    """stderr always; a rotating file (journald replacement) when configured,
    in which case stderr only carries warnings to keep nohup/cron logs quiet."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(fmt)
    root.addHandler(stderr_handler)
    if cfg.log_file is not None:
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            cfg.log_file, maxBytes=cfg.log_max_bytes, backupCount=cfg.log_backup_count
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        if not verbose:
            stderr_handler.setLevel(logging.WARNING)


def acquire_lock(db_path: Path):
    """One daemon per database. Returns the held fd (keep it referenced)."""
    lock_path = db_path.parent / "gpusaged.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit(f"another gpusaged already holds {lock_path}; refusing to start")
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd


class Daemon:
    def __init__(self, cfg: Config, fake: bool = False) -> None:
        self.cfg = cfg
        self.fake = fake
        self.stop_requested = False
        self.store = open_store(cfg)
        self.sim = None
        self.collector: Collector | None = None
        self.pipeline: Pipeline | None = None
        self._outage_since: float | None = None
        self._last_tick_ts: float | None = None
        self._ticks_since_reconcile = 0
        self._last_prune = 0.0

    # -- setup ----------------------------------------------------------------

    def _make_nvml(self):
        if self.fake:
            from gpusage.collect.fakesim import SimNvml

            if self.sim is None:
                self.sim = SimNvml()
            return self.sim
        return RealNvml()

    def _build_pipeline(self) -> None:
        procfs = ProcFS()
        self.collector = Collector(self._make_nvml())
        self.pipeline = Pipeline(
            store=self.store,
            collector=self.collector,
            sessionizer=Sessionizer(
                procfs,
                default_chain(self.cfg.system_uid_max),
                cmdline_max_len=self.cfg.cmdline_max_len,
                mask_patterns=self.cfg.cmdline_mask_patterns,
            ),
            integrator=TickIntegrator(self.cfg.sample_interval_s, self.cfg.gap_factor),
            hostname=self.cfg.hostname,
        )

    def recover(self, now: float) -> None:
        last = self.store.last_sample_ts()
        if last is not None and now - last > self.cfg.sample_interval_s * self.cfg.gap_factor:
            self.store.add_event(last, "gap", "daemon was down", duration_s=now - last)
            log.info("recorded coverage gap of %.0fs", now - last)
        closed = self.store.close_open_jobs(END_LOST, fallback_ts=now)
        if closed:
            log.info("closed %d orphaned jobs as lost (will reopen if still running)", closed)
        self.store.add_event(now, "start", f"gpusaged {__version__}")

    # -- loop -----------------------------------------------------------------

    def run(self, max_ticks: int | None = None) -> int:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._on_signal)
        self.recover(time.time())
        self._build_pipeline()

        interval = self.cfg.sample_interval_s
        next_mono = time.monotonic()
        ticks = 0
        while not self.stop_requested and (max_ticks is None or ticks < max_ticks):
            now = time.time()
            self._detect_stall(now)
            try:
                self._tick(now)
            except NvmlUnavailable as e:
                self._on_nvml_outage(now, e)
            except Exception:
                # One bad tick must not kill months of accounting.
                log.exception("tick failed")
            self._last_tick_ts = now
            ticks += 1
            self._maintenance_maybe(now)
            next_mono += interval
            sleep_for = next_mono - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_mono = time.monotonic()  # we're behind; don't burst
        self.store.add_event(time.time(), "stop", "clean shutdown")
        self.store.close()
        log.info("stopped after %d ticks", ticks)
        return 0

    def _tick(self, now: float) -> None:
        if self.pipeline is None or self._outage_since is not None:
            self._build_pipeline()  # (re)init NVML
        if self.fake and self.sim is not None:
            self.sim.advance(now)
        self._ticks_since_reconcile += 1
        if self._ticks_since_reconcile * self.cfg.sample_interval_s >= self.cfg.reconcile_interval_s:
            self.collector.refresh_devices()  # picks up MIG/hotplug changes
            self._ticks_since_reconcile = 0
        self.pipeline.run_tick(now)
        if self._outage_since is not None:
            self.store.add_event(
                self._outage_since, "gap", "nvml outage",
                duration_s=now - self._outage_since,
            )
            log.info("nvml recovered after %.0fs", now - self._outage_since)
            self._outage_since = None

    def _on_nvml_outage(self, now: float, err: NvmlUnavailable) -> None:
        if self._outage_since is None:
            self._outage_since = now
            self.store.add_event(now, "nvml_error", str(err))
            log.warning("nvml unavailable: %s (will keep retrying)", err)

    def _detect_stall(self, now: float) -> None:
        cap = self.cfg.sample_interval_s * self.cfg.gap_factor
        if self._last_tick_ts is not None and now - self._last_tick_ts > cap:
            self.store.add_event(
                self._last_tick_ts, "gap", "tick stall (suspend or overload)",
                duration_s=now - self._last_tick_ts,
            )

    def _on_signal(self, signum, frame) -> None:
        log.info("received signal %d, stopping", signum)
        self.stop_requested = True

    # -- maintenance ------------------------------------------------------------

    def _maintenance_maybe(self, now: float) -> None:
        if now - self._last_prune >= PRUNE_INTERVAL_S:
            self._last_prune = now
            try:
                gpu_n, proc_n = prune_raw(self.store, self.cfg.raw_retention_days, now)
                if gpu_n or proc_n:
                    log.debug("pruned %d device / %d process samples", gpu_n, proc_n)
            except sqlite3.Error:
                log.exception("raw sample pruning failed")

        local = datetime.fromtimestamp(now)
        if local.hour != self.cfg.maintenance_hour_local:
            return
        today = date.fromtimestamp(now).isoformat()
        if self.store.get_meta("last_maintenance") == today:
            return
        log.info("running nightly maintenance")
        result = self.store.integrity_check()
        if result != "ok":
            log.error("integrity_check: %s", result)
            self.store.add_event(now, "error", f"integrity_check: {result}"[:500])
        backup = self.cfg.backup_dir / f"usage-{today}.db.gz"
        try:
            self.store.backup_to(backup)
            for old in nightly_backups(self.cfg.backup_dir)[:-BACKUPS_KEPT]:
                old.unlink()
        except (OSError, sqlite3.Error) as e:
            log.error("backup failed: %s", e)
        self.store.incremental_vacuum()
        self.store.conn.execute("PRAGMA optimize")
        self.store.fix_permissions()  # checkpoints may recreate -wal/-shm
        self.store.set_meta("last_maintenance", today)


# -- migration -------------------------------------------------------------------


def _mib(n: float) -> str:
    return f"{n / 2**20:,.0f} MiB"


def _db_files_size(db_path: Path) -> int:
    return sum(
        p.stat().st_size
        for p in (db_path, db_path.with_name(db_path.name + "-wal"))
        if p.exists()
    )


def _gzip_file(src: Path, dest: Path) -> None:
    """Compress src to dest atomically, printing coarse progress."""
    total = max(1, src.stat().st_size)
    tmp = dest.with_name(dest.name + ".tmp")
    done, next_report = 0, 0.1
    try:
        with open(src, "rb") as fin, gzip.open(tmp, "wb", compresslevel=1) as fout:
            while chunk := fin.read(8 << 20):
                fout.write(chunk)
                done += len(chunk)
                if done / total >= next_report:
                    print(f"    {done / total:4.0%}", flush=True)
                    next_report += 0.1
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def migrate(cfg: Config, args) -> int:
    """One-time upgrade of an existing database to schema v2 (compact storage).

    Order matters for disk space: the old uncompressed daily backups (7 full
    copies of the database) are removed first, then one compressed copy of the
    current database is written, then the database is converted in place.
    The schema migration itself also runs automatically when the daemon
    starts; this command adds the backup, the cleanup and a report.
    """
    # Progress from the schema migration is logged; show it on the terminal,
    # interleaved correctly with our own prints even when piped to a file.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler):
            h.setLevel(logging.INFO)
    db = cfg.db_path
    try:
        lock = acquire_lock(db)
    except SystemExit:
        print("error: the daemon is running. Stop it first (systemctl --user stop gpusaged,\n"
              "or pkill -f 'gpusaged run' for cron setups) or use packaging/migrate.sh.",
              file=sys.stderr)
        return 1
    conn: sqlite3.Connection | None = None
    try:
        if not db.exists():
            print(f"no database at {db}; nothing to migrate")
            return 0
        conn = sqlite3.connect(db, timeout=60.0, isolation_level=None)
        version = schema_version(conn)
        if version > SCHEMA_VERSION:
            print(f"error: {db} is schema v{version}, newer than this gpusage "
                  f"(v{SCHEMA_VERSION}); upgrade the package", file=sys.stderr)
            return 1
        needs_upgrade = version < SCHEMA_VERSION
        legacy = [] if args.keep_old_backups else [
            p for p in nightly_backups(cfg.backup_dir) if p.suffix == ".db"
        ]
        db_size = _db_files_size(db)
        pre_backup = cfg.backup_dir / f"pre-v2-{date.today().isoformat()}.db.gz"

        print(f"database:       {db} ({_mib(db_size)}, schema v{version})")
        print(f"raw retention:  {cfg.raw_retention_days:g} day(s) of raw samples kept "
              "(raw_retention_days); older raw samples are dropped")
        if cfg.raw_retention_days > 1:
            print("                note: set raw_retention_days = 1 in the config for the "
                  "smallest footprint")
        if needs_upgrade:
            print("plan:           convert to the compact format (schema v2): per-job totals, "
                  "lean raw tables, then VACUUM")
            print("                " + (f"compressed pre-migration backup -> {pre_backup}"
                                        if not args.no_backup else "NO pre-migration backup"))
        else:
            print("plan:           already schema v2; prune raw samples and reclaim free space")
        if legacy:
            print(f"delete:         {len(legacy)} old uncompressed daily backup(s), "
                  f"{_mib(sum(p.stat().st_size for p in legacy))}:")
            for p in legacy:
                print(f"                  {p.name}")
        if not args.yes:
            try:
                reply = input("Continue? [y/N] ").strip().lower()
            except EOFError:
                reply = ""
            if reply not in ("y", "yes"):
                print("aborted; nothing changed.")
                return 1

        make_backup = needs_upgrade and not args.no_backup
        if needs_upgrade:
            print("checking database integrity (quick_check) ...", flush=True)
            result = conn.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                print(f"error: quick_check failed: {result}\nNothing was changed; "
                      "restore from a backup first.", file=sys.stderr)
                return 1
        if make_backup:
            # We hold the daemon lock, so after a full checkpoint the main
            # file alone is a consistent snapshot (readers never write it).
            # Done before deleting anything, so a busy reader aborts cleanly.
            busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            if busy:
                print("error: could not checkpoint the WAL (a reader holds it open); "
                      "close running gpusage TUIs and retry. Nothing was changed.",
                      file=sys.stderr)
                return 1

        for p in legacy:
            p.unlink()
            print(f"deleted {p}")

        if make_backup:
            free = shutil.disk_usage(cfg.backup_dir if cfg.backup_dir.exists()
                                     else db.parent).free
            if free < db.stat().st_size * 0.6:
                print(f"error: only {_mib(free)} free; the compressed backup may need up to "
                      f"{_mib(db.stat().st_size * 0.6)}. Free some space, or re-run with "
                      "--no-backup.", file=sys.stderr)
                return 1
            cfg.backup_dir.mkdir(parents=True, exist_ok=True)
            print(f"writing {pre_backup} ...", flush=True)
            _gzip_file(db, pre_backup)
            print(f"  done ({_mib(pre_backup.stat().st_size)})")
        conn.close()
        conn = None

        started = time.time()
        store = open_store(cfg)  # applies the v2 migration if needed
        try:
            prune_raw(store, cfg.raw_retention_days, time.time())
            store.incremental_vacuum()
            store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            jobs_with_stats = store.conn.execute(
                "SELECT COUNT(DISTINCT job_id) FROM job_gpu_stats").fetchone()[0]
            jobs_total = store.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            if needs_upgrade:
                store.add_event(time.time(), "migrate",
                                f"schema v{version} -> v{SCHEMA_VERSION}",
                                duration_s=time.time() - started)
        finally:
            store.close()

        print()
        print(f"done: {db} is now {_mib(_db_files_size(db))} (was {_mib(db_size)})")
        print(f"      per-job totals available for {jobs_with_stats} of {jobs_total} jobs "
              "(jobs whose raw samples were already pruned show '-')")
        if make_backup:
            print(f"      the pre-migration database is kept at {pre_backup};")
            print("      restoring it (gunzip, with the daemon stopped) also needs the "
                  "previous gpusage version")
        return 0
    finally:
        if conn is not None:
            conn.close()
        os.close(lock)  # releases the flock


# -- entry points ----------------------------------------------------------------


def preflight_db_path(cfg: Config, config_arg: Path | None) -> str | None:
    """Fail early with an actionable message instead of a raw traceback when
    db_path is not writable (the classic case: a stale /etc/gpusage/config.toml
    pointing an unprivileged daemon at a root-owned /var/lib path). Returns an
    error string, or None if the path is usable."""
    parent = cfg.db_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        if not os.access(parent, os.W_OK):
            raise PermissionError(f"{parent} is not writable")
        return None
    except OSError as e:
        config_source = Config._find_config_file(config_arg)
        if "GPUSAGE_DB" in os.environ:
            where = "set by $GPUSAGE_DB"
            fix = "  - unsetting/correcting $GPUSAGE_DB"
        elif config_source is not None:
            where = f"set by {config_source}"
            fix = f"  - removing/editing db_path in {config_source}"
        else:
            where = "the built-in default"
            fix = "  - setting GPUSAGE_DB=~/.local/share/gpusage/usage.db"
        return (
            f"cannot use database path {cfg.db_path} ({where}): {e}\n"
            "This usually means the path resolves to a directory the daemon cannot\n"
            "write (e.g. a stale root-owned /var/lib path). Fix by either:\n"
            f"{fix}, or\n"
            "  - pointing at a writable location under your home directory.\n"
            "The default unprivileged location is ~/.local/share/gpusage/usage.db."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpusaged", description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="config TOML path")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    run_p = sub.add_parser("run", help="run the sampling daemon (default)")
    run_p.add_argument("--fake", action="store_true", help="simulate GPUs (dev/demo)")
    run_p.add_argument("--ticks", type=int, default=None, help="stop after N ticks (debug)")
    reb_p = sub.add_parser("rebuild", help="recompute rollups from raw samples")
    reb_p.add_argument("--window", default="1w", help="window spec (e.g. 4w, all, A..B)")
    mig_p = sub.add_parser(
        "migrate", help="upgrade an existing database to the compact storage format"
    )
    mig_p.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    mig_p.add_argument("--no-backup", action="store_true",
                       help="skip the compressed pre-migration backup (no way back!)")
    mig_p.add_argument("--keep-old-backups", action="store_true",
                       help="keep the old uncompressed daily backups in the backup dir")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(cfg, args.verbose)

    err = preflight_db_path(cfg, args.config)
    if err is not None:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if args.cmd == "rebuild":
        lock = acquire_lock(cfg.db_path)  # refuses while the daemon runs
        store = open_store(cfg)
        window = resolve(args.window)
        first = store.conn.execute("SELECT MIN(ts) FROM samples_gpu").fetchone()[0]
        lo = window.start if window.start is not None else first
        if lo is None:
            log.info("no raw samples; nothing to rebuild")
            return 0
        log.info("rebuilding rollups %s", window.label)
        done = rebuild_range(store, lo, window.end, cfg.sample_interval_s, cfg.gap_factor)
        if done is None:
            log.warning("no hour in %s still has raw samples (raw_retention_days = %g); "
                        "nothing rebuilt", window.label, cfg.raw_retention_days)
        elif done[0] > hour_of(lo):
            log.warning("raw samples before %s are pruned; rebuilt only from there on",
                        datetime.fromtimestamp(done[0]).isoformat(timespec="minutes"))
        store.close()
        del lock
        return 0

    if args.cmd == "migrate":
        return migrate(cfg, args)

    # default: run
    fake = getattr(args, "fake", False)
    ticks = getattr(args, "ticks", None)
    lock = acquire_lock(cfg.db_path)
    daemon = Daemon(cfg, fake=fake)
    try:
        return daemon.run(max_ticks=ticks)
    finally:
        del lock


if __name__ == "__main__":
    sys.exit(main())
