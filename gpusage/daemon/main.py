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
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import signal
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
from gpusage.core.model import END_LOST
from gpusage.core.timewin import resolve
from gpusage.daemon.pipeline import Pipeline
from gpusage.session.sessionizer import Sessionizer
from gpusage.store.writer import Store

log = logging.getLogger("gpusaged")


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
        self.store = Store(cfg.db_path, cfg.visibility)
        self.sim = None
        self.collector: Collector | None = None
        self.pipeline: Pipeline | None = None
        self._outage_since: float | None = None
        self._last_tick_ts: float | None = None
        self._ticks_since_reconcile = 0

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
        local = datetime.fromtimestamp(now)
        if local.hour != self.cfg.maintenance_hour_local:
            return
        today = date.fromtimestamp(now).isoformat()
        if self.store.get_meta("last_maintenance") == today:
            return
        log.info("running nightly maintenance")
        gpu_n, proc_n = prune_raw(self.store, self.cfg.raw_retention_days, now)
        log.info("pruned %d device / %d process samples", gpu_n, proc_n)
        result = self.store.integrity_check()
        if result != "ok":
            log.error("integrity_check: %s", result)
            self.store.add_event(now, "error", f"integrity_check: {result}"[:500])
        backup = self.cfg.backup_dir / f"usage-{today}.db"
        try:
            self.store.backup_to(backup)
            backups = sorted(self.cfg.backup_dir.glob("usage-*.db"))
            for old in backups[:-7]:
                old.unlink()
        except OSError as e:
            log.error("backup failed: %s", e)
        self.store.conn.execute("PRAGMA optimize")
        self.store.fix_permissions()  # checkpoints may recreate -wal/-shm
        self.store.set_meta("last_maintenance", today)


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
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(cfg, args.verbose)

    err = preflight_db_path(cfg, args.config)
    if err is not None:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if args.cmd == "rebuild":
        lock = acquire_lock(cfg.db_path)  # refuses while the daemon runs
        store = Store(cfg.db_path, cfg.visibility)
        window = resolve(args.window)
        first = store.conn.execute("SELECT MIN(ts) FROM samples_gpu").fetchone()[0]
        lo = window.start if window.start is not None else first
        if lo is None:
            log.info("no raw samples; nothing to rebuild")
            return 0
        log.info("rebuilding rollups %s", window.label)
        rebuild_range(store, lo, window.end, cfg.sample_interval_s, cfg.gap_factor)
        store.close()
        del lock
        return 0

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
