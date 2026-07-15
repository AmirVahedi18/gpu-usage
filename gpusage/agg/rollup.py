"""Rebuild rollups from raw samples, and retention pruning.

Rebuild replays raw samples through the same TickIntegrator the daemon uses
live, then keeps only the hour buckets inside the requested range — segments
that started before the range fall into earlier (discarded) buckets, so range
edges are exact. While raw samples exist, rollups are a cache, not a source
of truth.
"""

from __future__ import annotations

from gpusage.agg.integrator import TickDeltas, TickIntegrator
from gpusage.core.metrics import HOUR, hour_of
from gpusage.core.model import DeviceSample, ProcSample
from gpusage.store.writer import Store


def rebuild_range(
    store: Store,
    lo: float,
    hi: float,
    nominal_interval: float,
    gap_factor: float = 2.0,
) -> None:
    lo_hour, hi_hour = hour_of(lo), hour_of(hi - 1) + int(HOUR)
    context_lo = lo_hour - nominal_interval * gap_factor

    proc_rows = store.conn.execute(
        """SELECT sp.ts, sp.job_id, sp.gpu_uuid, sp.sm_util_pct, sp.mem_used_mib,
                  sp.util_method, j.uid
           FROM samples_proc sp JOIN jobs j ON j.job_id = sp.job_id
           WHERE sp.ts >= ? AND sp.ts < ? ORDER BY sp.ts""",
        (context_lo, hi_hour),
    ).fetchall()
    dev_rows = store.conn.execute(
        "SELECT ts, gpu_uuid, util_pct, mem_used_mib FROM samples_gpu"
        " WHERE ts >= ? AND ts < ? ORDER BY ts",
        (context_lo, hi_hour),
    ).fetchall()

    # Group both streams into ticks by exact timestamp (the collector stamps
    # one ts per tick).
    ticks: dict[float, tuple[list[DeviceSample], list[tuple[int, ProcSample]]]] = {}
    for ts, gpu_uuid, util, mem in dev_rows:
        ticks.setdefault(ts, ([], []))[0].append(
            DeviceSample(ts=ts, gpu_uuid=gpu_uuid, util_pct=util, mem_used_mib=mem)
        )
    for ts, job_id, gpu_uuid, sm_util, mem, method, uid in proc_rows:
        ticks.setdefault(ts, ([], []))[1].append(
            (uid, ProcSample(ts=ts, job_id=job_id, gpu_uuid=gpu_uuid,
                             sm_util_pct=sm_util, mem_used_mib=mem, util_method=method))
        )

    integrator = TickIntegrator(nominal_interval, gap_factor)
    total = TickDeltas()
    for ts in sorted(ticks):
        devices, procs = ticks[ts]
        total.merge(integrator.integrate(ts, devices, procs))

    with store.tick_transaction():
        store.delete_rollups_between(lo_hour, hi_hour)
        for (hour, uid, gpu_uuid), delta in total.user.items():
            if lo_hour <= hour < hi_hour:
                store.add_user_rollup_delta(hour, uid, gpu_uuid, delta.acc, delta.occupied_s)
        for (hour, gpu_uuid), delta in total.gpu.items():
            if lo_hour <= hour < hi_hour:
                store.add_gpu_rollup_delta(hour, gpu_uuid, delta.acc, delta.occupied_s)


def prune_raw(store: Store, retention_days: int, now: float) -> tuple[int, int]:
    cutoff = now - retention_days * 86400.0
    with store.tick_transaction():
        return store.prune_raw_samples(cutoff)
