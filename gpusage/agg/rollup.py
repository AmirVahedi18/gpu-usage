"""Rebuild rollups from raw samples, and retention pruning.

Rebuild replays raw samples through the same TickIntegrator the daemon uses
live, then keeps only the hour buckets inside the requested range — segments
that started before the range fall into earlier (discarded) buckets, so range
edges are exact. Raw samples are only kept for a short retention window, so
rebuild is clamped to hours whose raw data is still complete; rollups and job
stats older than that are the source of truth.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import groupby

from gpusage.agg.integrator import TickDeltas, TickIntegrator
from gpusage.core.metrics import HOUR, hour_of
from gpusage.core.model import DeviceSample, ProcSample
from gpusage.store.writer import Store


def _ceil_hour(ts: float) -> int:
    h = hour_of(ts)
    return h if h == ts else h + int(HOUR)


def _iter_ticks(
    store: Store, lo: float, hi: float
) -> Iterator[tuple[float, list[DeviceSample], list[tuple[int, ProcSample]]]]:
    """Stream (ts, device samples, (uid, proc sample)) per tick in time order,
    grouped by exact timestamp (the collector stamps one ts per tick)."""
    dev_rows = store.conn.execute(
        "SELECT ts, gpu_uuid, util_pct, mem_used_mib FROM samples_gpu"
        " WHERE ts >= ? AND ts < ? ORDER BY ts",
        (lo, hi),
    )
    proc_rows = store.conn.execute(
        """SELECT sp.ts, sp.job_id, sp.gpu_uuid, sp.sm_util_pct, sp.mem_used_mib,
                  sp.util_method, j.uid
           FROM samples_proc sp JOIN jobs j ON j.job_id = sp.job_id
           WHERE sp.ts >= ? AND sp.ts < ? ORDER BY sp.ts""",
        (lo, hi),
    )
    devs = (
        (ts, [DeviceSample(ts=r[0], gpu_uuid=r[1], util_pct=r[2], mem_used_mib=r[3])
              for r in grp])
        for ts, grp in groupby(dev_rows, key=lambda r: r[0])
    )
    procs = (
        (ts, [(r[6], ProcSample(ts=r[0], job_id=r[1], gpu_uuid=r[2], sm_util_pct=r[3],
                                mem_used_mib=r[4], util_method=r[5])) for r in grp])
        for ts, grp in groupby(proc_rows, key=lambda r: r[0])
    )
    d, p = next(devs, None), next(procs, None)
    while d is not None or p is not None:
        if p is None or (d is not None and d[0] < p[0]):
            yield d[0], d[1], []
            d = next(devs, None)
        elif d is None or p[0] < d[0]:
            yield p[0], [], p[1]
            p = next(procs, None)
        else:
            yield d[0], d[1], p[1]
            d, p = next(devs, None), next(procs, None)


def rebuild_range(
    store: Store,
    lo: float,
    hi: float,
    nominal_interval: float,
    gap_factor: float = 2.0,
) -> tuple[int, int] | None:
    """Recompute rollups (and job stats of jobs fully inside the replay) from
    raw samples. Returns the (lo_hour, hi_hour) actually rebuilt, or None if
    no hour in the range still has complete raw data."""
    cap = nominal_interval * gap_factor
    lo_hour, hi_hour = hour_of(lo), hour_of(hi - 1) + int(HOUR)
    pruned_before = store.get_meta("raw_pruned_before")
    if pruned_before is not None:
        # The first hour whose replay context (cap seconds before it) survived.
        lo_hour = max(lo_hour, _ceil_hour(float(pruned_before) + cap))
    if lo_hour >= hi_hour:
        return None
    context_lo = lo_hour - cap

    integrator = TickIntegrator(nominal_interval, gap_factor)
    total = TickDeltas()
    for ts, devices, procs in _iter_ticks(store, context_lo, hi_hour):
        total.merge(integrator.integrate(ts, devices, procs))

    # A job's stats can only be recomputed if the replay saw its whole life:
    # no raw samples outside the replay, and none possibly pruned already.
    complete = {job_id for job_id, _ in total.job}
    complete -= {
        r[0]
        for r in store.conn.execute(
            "SELECT DISTINCT job_id FROM samples_proc WHERE ts < ? OR ts >= ?",
            (context_lo, hi_hour),
        )
    }
    if pruned_before is not None:
        complete -= {
            r[0]
            for r in store.conn.execute(
                "SELECT job_id FROM jobs WHERE started_at < ?", (float(pruned_before),)
            )
        }

    with store.tick_transaction():
        store.delete_rollups_between(lo_hour, hi_hour)
        for (hour, uid, gpu_uuid), delta in total.user.items():
            if lo_hour <= hour < hi_hour:
                store.add_user_rollup_delta(hour, uid, gpu_uuid, delta.acc, delta.occupied_s)
        for (hour, gpu_uuid), delta in total.gpu.items():
            if lo_hour <= hour < hi_hour:
                store.add_gpu_rollup_delta(hour, gpu_uuid, delta.acc, delta.occupied_s)
        store.conn.executemany(
            "DELETE FROM job_gpu_stats WHERE job_id = ?", [(j,) for j in complete]
        )
        for (job_id, gpu_uuid), delta in total.job.items():
            if job_id in complete:
                store.add_job_delta(job_id, gpu_uuid, delta)
    return lo_hour, hi_hour


def prune_raw(store: Store, retention_days: float, now: float) -> tuple[int, int]:
    cutoff = now - retention_days * 86400.0
    with store.tick_transaction():
        return store.prune_raw_samples(cutoff)
