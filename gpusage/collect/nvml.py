"""NVML backends.

RealNvml talks to the driver through nvidia-ml-py (never by parsing
nvidia-smi, which can hang when the driver is wedged; NVML calls fail fast).
Every call is wrapped: on driver trouble the collector raises NvmlUnavailable
and the daemon backs off, re-initializes, and records a coverage gap.

FakeNvml is an in-memory stand-in used by tests and `gpusaged --fake`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from gpusage.core.model import DeviceInfo, DeviceSample


class NvmlUnavailable(Exception):
    """The driver is not answering; back off and re-init."""


@dataclass(frozen=True)
class GpuProc:
    pid: int
    mem_used_mib: float


class NvmlBackend(Protocol):
    def devices(self) -> list[DeviceInfo]: ...

    def device_sample(self, uuid: str, ts: float) -> DeviceSample: ...

    def compute_procs(self, uuid: str) -> list[GpuProc]: ...

    def proc_utilization(self, uuid: str) -> dict[int, float] | None:
        """Per-pid SM utilization (%) since the previous call; None if the
        driver/device cannot provide it (old driver, MIG)."""
        ...

    def shutdown(self) -> None: ...


class RealNvml:
    def __init__(self) -> None:
        try:
            import pynvml
        except ImportError as e:
            raise NvmlUnavailable(
                "nvidia-ml-py is not installed (pip install 'gpusage[nvml]')"
            ) from e
        self._nv = pynvml
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as e:
            raise NvmlUnavailable(f"nvmlInit failed: {e}") from e
        self._handles: dict[str, object] = {}
        # microsecond timestamp of the previous proc_utilization query, per device
        self._last_util_query_us: dict[str, int] = {}
        self._perproc_supported: dict[str, bool] = {}

    def _wrap(self, fn, *args):
        try:
            return fn(*args)
        except self._nv.NVMLError as e:
            raise NvmlUnavailable(str(e)) from e

    def devices(self) -> list[DeviceInfo]:
        nv = self._nv
        out: list[DeviceInfo] = []
        self._handles.clear()
        count = self._wrap(nv.nvmlDeviceGetCount)
        for i in range(count):
            h = self._wrap(nv.nvmlDeviceGetHandleByIndex, i)
            uuid = _to_str(self._wrap(nv.nvmlDeviceGetUUID, h))
            name = _to_str(self._wrap(nv.nvmlDeviceGetName, h))
            mem = self._wrap(nv.nvmlDeviceGetMemoryInfo, h)
            mig_children = self._mig_children(h, uuid, i, name)
            if mig_children:
                out.extend(mig_children)
            self._handles[uuid] = h
            out.append(
                DeviceInfo(
                    uuid=uuid, index=i, name=name,
                    mem_total_mib=int(mem.total / (1024 * 1024)),
                )
            )
        return out

    def _mig_children(self, parent_handle, parent_uuid, parent_idx, parent_name):
        nv = self._nv
        try:
            if nv.nvmlDeviceGetMigMode(parent_handle)[0] != nv.NVML_DEVICE_MIG_ENABLE:
                return []
        except nv.NVMLError:
            return []  # MIG not supported on this device
        children = []
        try:
            max_migs = nv.nvmlDeviceGetMaxMigDeviceCount(parent_handle)
            for j in range(max_migs):
                try:
                    mh = nv.nvmlDeviceGetMigDeviceHandleByIndex(parent_handle, j)
                except nv.NVMLError:
                    continue
                uuid = _to_str(nv.nvmlDeviceGetUUID(mh))
                mem = nv.nvmlDeviceGetMemoryInfo(mh)
                self._handles[uuid] = mh
                children.append(
                    DeviceInfo(
                        uuid=uuid, index=parent_idx, name=f"{parent_name} MIG {j}",
                        mem_total_mib=int(mem.total / (1024 * 1024)),
                        is_mig=True, parent_uuid=parent_uuid,
                    )
                )
        except nv.NVMLError:
            pass
        return children

    def _handle(self, uuid: str):
        h = self._handles.get(uuid)
        if h is None:
            raise NvmlUnavailable(f"no handle for {uuid}; device set changed")
        return h

    def device_sample(self, uuid: str, ts: float) -> DeviceSample:
        nv = self._nv
        h = self._handle(uuid)
        mem = self._wrap(nv.nvmlDeviceGetMemoryInfo, h)
        try:
            util = nv.nvmlDeviceGetUtilizationRates(h).gpu
        except nv.NVMLError:
            util = 0.0  # MIG devices don't expose device-level utilization
        power = _try(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0, nv)
        temp = _try(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU), nv)
        clock = _try(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv)
        return DeviceSample(
            ts=ts, gpu_uuid=uuid, util_pct=float(util),
            mem_used_mib=mem.used / (1024 * 1024),
            power_w=power, temp_c=temp, sm_clock_mhz=clock,
        )

    def compute_procs(self, uuid: str) -> list[GpuProc]:
        nv = self._nv
        h = self._handle(uuid)
        procs: dict[int, float] = {}
        for getter in (
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetGraphicsRunningProcesses_v3",
            "nvmlDeviceGetMPSComputeRunningProcesses_v3",
        ):
            fn = getattr(nv, getter, None)
            if fn is None:
                continue
            try:
                entries = fn(h)
            except nv.NVMLError:
                continue
            for p in entries:
                mem = p.usedGpuMemory
                mem_mib = 0.0 if mem is None or mem >= 2**63 else mem / (1024 * 1024)
                procs[p.pid] = max(procs.get(p.pid, 0.0), mem_mib)
        return [GpuProc(pid=pid, mem_used_mib=m) for pid, m in procs.items()]

    def proc_utilization(self, uuid: str) -> dict[int, float] | None:
        nv = self._nv
        if self._perproc_supported.get(uuid) is False:
            return None
        h = self._handle(uuid)
        since = self._last_util_query_us.get(uuid, 0)
        try:
            samples = nv.nvmlDeviceGetProcessUtilization(h, since)
        except nv.NVMLError as e:
            code = getattr(e, "value", None)
            if code == nv.NVML_ERROR_NOT_FOUND:
                return {}  # supported, just no activity since last query
            if code in (nv.NVML_ERROR_NOT_SUPPORTED, nv.NVML_ERROR_INVALID_ARGUMENT):
                self._perproc_supported[uuid] = False
                return None
            raise NvmlUnavailable(str(e)) from e
        self._perproc_supported[uuid] = True
        agg: dict[int, list[float]] = {}
        newest = since
        for s in samples:
            newest = max(newest, s.timeStamp)
            agg.setdefault(s.pid, []).append(float(s.smUtil))
        self._last_util_query_us[uuid] = newest
        return {pid: sum(v) / len(v) for pid, v in agg.items()}

    def shutdown(self) -> None:
        try:
            self._nv.nvmlShutdown()
        except self._nv.NVMLError:
            pass


def _to_str(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _try(fn, nv):
    try:
        return float(fn())
    except nv.NVMLError:
        return None


# ---------------------------------------------------------------------------


@dataclass
class FakeProc:
    pid: int
    mem_used_mib: float
    sm_util_pct: float


@dataclass
class FakeDevice:
    info: DeviceInfo
    util_pct: float = 0.0
    procs: list[FakeProc] = field(default_factory=list)
    perproc_supported: bool = True


class FakeNvml:
    """Deterministic in-memory backend for tests and demo mode."""

    def __init__(self, devices: list[FakeDevice]) -> None:
        self._devices = {d.info.uuid: d for d in devices}

    def devices(self) -> list[DeviceInfo]:
        return [d.info for d in self._devices.values()]

    def device_sample(self, uuid: str, ts: float) -> DeviceSample:
        d = self._devices[uuid]
        used = sum(p.mem_used_mib for p in d.procs)
        return DeviceSample(
            ts=ts, gpu_uuid=uuid, util_pct=d.util_pct, mem_used_mib=used,
            power_w=80.0 + 3.0 * d.util_pct, temp_c=35.0 + 0.4 * d.util_pct,
            sm_clock_mhz=1400.0,
        )

    def compute_procs(self, uuid: str) -> list[GpuProc]:
        return [GpuProc(p.pid, p.mem_used_mib) for p in self._devices[uuid].procs]

    def proc_utilization(self, uuid: str) -> dict[int, float] | None:
        d = self._devices[uuid]
        if not d.perproc_supported or d.info.is_mig:
            return None
        return {p.pid: p.sm_util_pct for p in d.procs}

    def shutdown(self) -> None:
        pass
