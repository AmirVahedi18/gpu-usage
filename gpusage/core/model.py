"""Core value types shared by collector, storage, and reporting. No I/O here."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

# How a per-process utilization figure was obtained (best to worst).
UTIL_PERPROC = "perproc"        # driver-reported per-process SM utilization
UTIL_MEMSHARE = "memshare"      # device util prorated by GPU-memory share
UTIL_EQUALSPLIT = "equalsplit"  # device util split evenly across residents
UTIL_MIG_MEM = "mig-mem"        # MIG: memory residency only, util unknown

# Attribution sources, in plugin-chain order.
ATTRIB_SLURM = "slurm"
ATTRIB_CONTAINER = "container"
ATTRIB_MPS = "mps"
ATTRIB_SYSTEM = "system"
ATTRIB_BARE = "bare"

# Job end reasons.
END_EXITED = "exited"        # process tree observed to exit
END_LOST = "lost"            # daemon crash/reboot; closed at last-seen sample
END_DAEMON_STOP = "daemon_stop"  # clean daemon shutdown with job still running


def job_id_for(boot_id: str, pid: int, starttime_ticks: int) -> str:
    """Stable job identity that survives PID reuse and reboots."""
    raw = f"{boot_id}:{pid}:{starttime_ticks}".encode()
    return hashlib.sha1(raw).hexdigest()[:16]


@dataclass(frozen=True)
class DeviceInfo:
    uuid: str
    index: int
    name: str
    mem_total_mib: int
    is_mig: bool = False
    parent_uuid: str | None = None


@dataclass(frozen=True)
class DeviceSample:
    ts: float
    gpu_uuid: str
    util_pct: float
    mem_used_mib: float
    power_w: float | None = None
    temp_c: float | None = None
    sm_clock_mhz: float | None = None


@dataclass(frozen=True)
class ProcSample:
    ts: float
    job_id: str
    gpu_uuid: str
    sm_util_pct: float | None  # None when unknowable (e.g. MIG)
    mem_used_mib: float
    util_method: str
    cpu_pct: float | None = None
    rss_mib: float | None = None


@dataclass(frozen=True)
class ProcessInfo:
    """A point-in-time /proc view of one process."""

    pid: int
    starttime_ticks: int
    ppid: int
    pgid: int
    sid: int
    uid: int
    username: str
    cmdline: str
    cgroup: str
    cpu_ticks: int  # utime + stime, for cpu%% deltas between ticks
    rss_mib: float


@dataclass(frozen=True)
class Attribution:
    uid: int
    username: str
    source: str  # one of the ATTRIB_* constants
    container_id: str | None = None
    slurm_job_id: str | None = None


@dataclass
class Job:
    job_id: str
    uid: int
    username: str
    leader_pid: int
    starttime_ticks: int
    cmdline: str
    attrib_source: str
    started_at: float
    ended_at: float | None = None
    end_reason: str | None = None
    container_id: str | None = None
    slurm_job_id: str | None = None
