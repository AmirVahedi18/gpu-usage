"""Pure metric math: gap-capped time integration over samples.

Everything downstream (rollups, reports) is built from segments: a sample taken
at t1 describes the interval (t0, t1] since the previous sample (NVML's
per-process utilization API has exactly these semantics). Integrals are sums of
value x dt over segments; averages are time-weighted; a gap longer than
gap_factor x nominal interval is never integrated over (under-count on daemon
stalls, never over-count).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

HOUR = 3600.0
MIB_PER_GIB = 1024.0


def hour_of(ts: float) -> int:
    """UTC hour bucket (epoch seconds, floor)."""
    return int(ts // HOUR) * int(HOUR)


def cap_dt(dt: float, nominal_interval: float, gap_factor: float = 2.0) -> float:
    """Clamp a sample gap: negative -> 0 (clock weirdness), too long -> cap."""
    return max(0.0, min(dt, nominal_interval * gap_factor))


def split_by_hour(t0: float, t1: float) -> Iterator[tuple[int, float, float]]:
    """Split [t0, t1] at UTC hour boundaries -> (hour_bucket, seg_start, seg_end).

    Segment durations sum exactly to t1 - t0, so hourly rollups add up to the
    raw integral with no boundary loss.
    """
    if t1 <= t0:
        return
    cur = t0
    while cur < t1:
        bucket = hour_of(cur)
        seg_end = min(t1, bucket + HOUR)
        yield bucket, cur, seg_end
        cur = seg_end


@dataclass
class MetricAccum:
    """Accumulates one (user, gpu) or (gpu,) bucket. Additive and mergeable."""

    residency_s: float = 0.0
    utilized_s: float = 0.0      # sum(util/100 * dt), only where util is known
    gb_s: float = 0.0            # sum(mem_gib * dt)
    util_dt_sum: float = 0.0     # sum(util_pct * dt) for time-weighted average
    util_known_dt: float = 0.0   # sum(dt) where util was known
    mem_dt_sum: float = 0.0      # sum(mem_mib * dt)
    dt_sum: float = 0.0
    peak_util_pct: float = 0.0
    peak_mem_mib: float = 0.0
    samples: int = 0
    jobs_seen: set[str] = field(default_factory=set)

    def add_segment(
        self,
        dt: float,
        sm_util_pct: float | None,
        mem_used_mib: float,
        job_id: str | None = None,
        count_sample: bool = True,
    ) -> None:
        if dt < 0:
            raise ValueError(f"negative dt: {dt}")
        self.residency_s += dt
        self.gb_s += (mem_used_mib / MIB_PER_GIB) * dt
        self.mem_dt_sum += mem_used_mib * dt
        self.dt_sum += dt
        if sm_util_pct is not None:
            self.utilized_s += (sm_util_pct / 100.0) * dt
            self.util_dt_sum += sm_util_pct * dt
            self.util_known_dt += dt
            self.peak_util_pct = max(self.peak_util_pct, sm_util_pct)
        self.peak_mem_mib = max(self.peak_mem_mib, mem_used_mib)
        if count_sample:
            self.samples += 1
        if job_id is not None:
            self.jobs_seen.add(job_id)

    def merge(self, other: "MetricAccum") -> None:
        self.residency_s += other.residency_s
        self.utilized_s += other.utilized_s
        self.gb_s += other.gb_s
        self.util_dt_sum += other.util_dt_sum
        self.util_known_dt += other.util_known_dt
        self.mem_dt_sum += other.mem_dt_sum
        self.dt_sum += other.dt_sum
        self.peak_util_pct = max(self.peak_util_pct, other.peak_util_pct)
        self.peak_mem_mib = max(self.peak_mem_mib, other.peak_mem_mib)
        self.samples += other.samples
        self.jobs_seen |= other.jobs_seen

    @property
    def avg_util_pct(self) -> float | None:
        if self.util_known_dt <= 0:
            return None
        return self.util_dt_sum / self.util_known_dt

    @property
    def avg_mem_mib(self) -> float | None:
        if self.dt_sum <= 0:
            return None
        return self.mem_dt_sum / self.dt_sum

    @property
    def efficiency(self) -> float | None:
        """utilized / residency, over the part of residency where util is known."""
        if self.util_known_dt <= 0:
            return None
        return self.utilized_s / self.util_known_dt
