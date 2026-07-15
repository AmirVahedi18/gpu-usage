"""Turns a stream of ticks into hourly rollup deltas.

A sample at ts describes the interval since that key's previous sample
(gap-capped); the first observation of a key contributes one nominal
interval. Segments are split at hour boundaries so hourly buckets sum
exactly to the raw integrals. The same code path serves live ticks and
rebuild-from-raw, which is what makes rebuilds byte-identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gpusage.core.metrics import MetricAccum, cap_dt, split_by_hour
from gpusage.core.model import DeviceSample, ProcSample


@dataclass
class RollupDelta:
    acc: MetricAccum = field(default_factory=MetricAccum)
    occupied_s: float = 0.0


@dataclass
class TickDeltas:
    # (hour_ts, uid, gpu_uuid) -> delta
    user: dict[tuple[int, int, str], RollupDelta] = field(default_factory=dict)
    # (hour_ts, gpu_uuid) -> delta
    gpu: dict[tuple[int, str], RollupDelta] = field(default_factory=dict)

    def merge(self, other: "TickDeltas") -> None:
        for key, d in other.user.items():
            mine = self.user.setdefault(key, RollupDelta())
            mine.acc.merge(d.acc)
            mine.occupied_s += d.occupied_s
        for key, d in other.gpu.items():
            mine = self.gpu.setdefault(key, RollupDelta())
            mine.acc.merge(d.acc)
            mine.occupied_s += d.occupied_s


class TickIntegrator:
    def __init__(self, nominal_interval: float, gap_factor: float = 2.0) -> None:
        self.nominal = nominal_interval
        self.gap_factor = gap_factor
        self._last_job_gpu: dict[tuple[str, str], float] = {}
        self._last_user_gpu: dict[tuple[int, str], float] = {}
        self._last_dev: dict[str, float] = {}

    def _dt(self, last: float | None, ts: float) -> float:
        if last is None:
            return self.nominal
        return cap_dt(ts - last, self.nominal, self.gap_factor)

    def integrate(
        self,
        ts: float,
        device_samples: list[DeviceSample],
        proc_entries: list[tuple[int, ProcSample]],  # (uid, sample)
    ) -> TickDeltas:
        out = TickDeltas()

        # Per-job-per-gpu residency/utilization/memory -> user buckets.
        # dt is computed once per (job, gpu) and applied to every process of
        # that job on that gpu (residency counts each resident process).
        by_job_gpu: dict[tuple[str, str], list[tuple[int, ProcSample]]] = {}
        for uid, s in proc_entries:
            by_job_gpu.setdefault((s.job_id, s.gpu_uuid), []).append((uid, s))
        for key, entries in by_job_gpu.items():
            dt = self._dt(self._last_job_gpu.get(key), ts)
            self._last_job_gpu[key] = ts
            segs = list(split_by_hour(ts - dt, ts))
            for uid, s in entries:
                for i, (hour, lo, hi) in enumerate(segs):
                    delta = out.user.setdefault((hour, uid, s.gpu_uuid), RollupDelta())
                    delta.acc.add_segment(
                        hi - lo, s.sm_util_pct, s.mem_used_mib,
                        count_sample=(i == len(segs) - 1),
                    )

        # User occupancy: once per (uid, gpu) per tick, regardless of job count.
        for uid, gpu_uuid in {(uid, s.gpu_uuid) for uid, s in proc_entries}:
            key = (uid, gpu_uuid)
            dt = self._dt(self._last_user_gpu.get(key), ts)
            self._last_user_gpu[key] = ts
            for hour, lo, hi in split_by_hour(ts - dt, ts):
                delta = out.user.setdefault((hour, uid, gpu_uuid), RollupDelta())
                delta.occupied_s += hi - lo

        # Device-level utilization and occupancy.
        occupied_gpus = {s.gpu_uuid for _, s in proc_entries}
        for d in device_samples:
            dt = self._dt(self._last_dev.get(d.gpu_uuid), ts)
            self._last_dev[d.gpu_uuid] = ts
            segs = list(split_by_hour(ts - dt, ts))
            for i, (hour, lo, hi) in enumerate(segs):
                delta = out.gpu.setdefault((hour, d.gpu_uuid), RollupDelta())
                delta.acc.add_segment(
                    hi - lo, d.util_pct, d.mem_used_mib,
                    count_sample=(i == len(segs) - 1),
                )
                if d.gpu_uuid in occupied_gpus:
                    delta.occupied_s += hi - lo

        self._prune(ts)
        return out

    def _prune(self, ts: float) -> None:
        """Drop last-seen state for keys idle past the gap cap; their next
        appearance restarts at one nominal interval anyway."""
        horizon = ts - self.nominal * self.gap_factor * 2
        for d in (self._last_job_gpu, self._last_user_gpu, self._last_dev):
            stale = [k for k, last in d.items() if last < horizon]
            for k in stale:
                del d[k]
