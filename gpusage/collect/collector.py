"""One sampling tick: device samples plus per-process GPU readings with the
utilization-attribution ladder applied.

Ladder (best to worst, recorded per sample so reports can state their quality):
  perproc    driver-reported per-process SM utilization
  memshare   device utilization prorated by each process's GPU-memory share
  equalsplit device utilization split evenly across resident processes
  mig-mem    MIG: utilization unknowable, memory residency only
"""

from __future__ import annotations

from dataclasses import dataclass

from gpusage.core.model import (
    UTIL_EQUALSPLIT,
    UTIL_MEMSHARE,
    UTIL_MIG_MEM,
    UTIL_PERPROC,
    DeviceInfo,
    DeviceSample,
)
from gpusage.collect.nvml import NvmlBackend


@dataclass(frozen=True)
class GpuProcRead:
    pid: int
    gpu_uuid: str
    mem_used_mib: float
    sm_util_pct: float | None
    util_method: str


@dataclass(frozen=True)
class TickData:
    ts: float
    devices: list[DeviceInfo]
    device_samples: list[DeviceSample]
    proc_reads: list[GpuProcRead]


class Collector:
    def __init__(self, nvml: NvmlBackend) -> None:
        self.nvml = nvml
        self._devices: list[DeviceInfo] = []

    def refresh_devices(self) -> list[DeviceInfo]:
        self._devices = self.nvml.devices()
        return self._devices

    def tick(self, ts: float) -> TickData:
        if not self._devices:
            self.refresh_devices()
        device_samples: list[DeviceSample] = []
        proc_reads: list[GpuProcRead] = []
        for dev in self._devices:
            sample = self.nvml.device_sample(dev.uuid, ts)
            device_samples.append(sample)
            procs = self.nvml.compute_procs(dev.uuid)
            if not procs:
                continue
            perproc = None if dev.is_mig else self.nvml.proc_utilization(dev.uuid)
            proc_reads.extend(self._attribute(dev, sample, procs, perproc))
        return TickData(
            ts=ts, devices=list(self._devices),
            device_samples=device_samples, proc_reads=proc_reads,
        )

    def _attribute(self, dev, sample, procs, perproc) -> list[GpuProcRead]:
        out = []
        total_mem = sum(p.mem_used_mib for p in procs)
        for p in procs:
            if dev.is_mig:
                util, method = None, UTIL_MIG_MEM
            elif perproc is not None and p.pid in perproc:
                util, method = perproc[p.pid], UTIL_PERPROC
            elif perproc is not None and len(procs) == 1:
                # Supported but no activity sample for the sole resident:
                # device utilization is entirely attributable to it.
                util, method = sample.util_pct, UTIL_PERPROC
            elif total_mem > 0:
                util = sample.util_pct * (p.mem_used_mib / total_mem)
                method = UTIL_MEMSHARE
            else:
                util = sample.util_pct / len(procs)
                method = UTIL_EQUALSPLIT
            out.append(
                GpuProcRead(
                    pid=p.pid, gpu_uuid=dev.uuid, mem_used_mib=p.mem_used_mib,
                    sm_util_pct=util, util_method=method,
                )
            )
        return out
