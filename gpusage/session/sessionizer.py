"""Job state machine: groups GPU processes into jobs and tracks their lifecycle.

A job is a process group of one user: (uid, pgid). A trainer and its
DataLoader workers share a pgid; two trainings launched from the same shell
get distinct pgids. The job_id is derived deterministically from
(boot_id, leader pid, leader starttime), so after a daemon restart the same
running process tree maps to the same job and is *reopened* rather than
duplicated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gpusage.collect.collector import GpuProcRead
from gpusage.collect.procfs import ProcFS
from gpusage.core.model import END_EXITED, Attribution, Job, ProcessInfo, ProcSample, job_id_for
from gpusage.attrib.base import AttributionChain


def mask_cmdline(cmdline: str, patterns: tuple[str, ...], max_len: int) -> str:
    for p in patterns:
        cmdline = re.sub(p, "***", cmdline)
    return cmdline[:max_len]


@dataclass
class _PidState:
    info: ProcessInfo
    job_key: tuple[int, int]  # (uid, pgid)
    last_cpu_ticks: int
    last_ts: float


@dataclass
class _JobState:
    job: Job
    pids: set[int] = field(default_factory=set)
    last_seen: float = 0.0
    missing_ticks: int = 0


@dataclass
class SessionUpdate:
    proc_samples: list[tuple[Attribution, ProcSample]]
    opened_jobs: list[Job]
    closed_jobs: list[tuple[str, float, str]]  # (job_id, ended_at, reason)


class Sessionizer:
    def __init__(
        self,
        procfs: ProcFS,
        chain: AttributionChain,
        cmdline_max_len: int = 512,
        mask_patterns: tuple[str, ...] = (),
        close_grace_ticks: int = 1,
    ) -> None:
        self.procfs = procfs
        self.chain = chain
        self.boot_id = procfs.boot_id()
        self.btime = self._read_btime()
        self.cmdline_max_len = cmdline_max_len
        self.mask_patterns = mask_patterns
        self.close_grace_ticks = close_grace_ticks
        self._pids: dict[int, _PidState] = {}
        self._jobs: dict[tuple[int, int], _JobState] = {}
        self._attribs: dict[tuple[int, int], Attribution] = {}

    def _read_btime(self) -> float:
        for line in (self.procfs.root / "stat").read_text().splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
        return 0.0

    def _start_wallclock(self, starttime_ticks: int) -> float:
        return self.btime + starttime_ticks / self.procfs.clk_tck

    # -- main entry point -----------------------------------------------------

    def observe(self, ts: float, reads: list[GpuProcRead]) -> SessionUpdate:
        opened: list[Job] = []
        samples: list[tuple[Attribution, ProcSample]] = []

        # 1. Resolve each distinct pid once (a pid may appear on several GPUs).
        infos: dict[int, ProcessInfo | None] = {}
        for r in reads:
            if r.pid not in infos:
                infos[r.pid] = self._resolve(r.pid, ts)

        # 2. Group this tick's pids into job keys, creating jobs as needed.
        closed: list[tuple[str, float, str]] = []
        groups: dict[tuple[int, int], list[ProcessInfo]] = {}
        for pid, info in infos.items():
            if info is not None:
                groups.setdefault((info.uid, info.pgid), []).append(info)
        for key, members in groups.items():
            state = self._jobs.get(key)
            if state is not None:
                # Leader PID reuse: same (uid, pgid) but a different process.
                leader = next(
                    (m for m in members if m.pid == state.job.leader_pid), None
                )
                if leader is not None and leader.starttime_ticks != state.job.starttime_ticks:
                    closed.append((state.job.job_id, state.last_seen, END_EXITED))
                    del self._jobs[key]
                    self._attribs.pop(key, None)
                    state = None
            if state is None:
                job = self._create_job(key, members, ts)
                state = _JobState(job=job)
                self._jobs[key] = state
                opened.append(job)
            state.pids |= {m.pid for m in members}
            state.last_seen = ts
            state.missing_ticks = 0

        # 3. CPU%% once per pid per tick (a pid may sit on several GPUs), then
        # emit one sample per (pid, gpu) read.
        cpu_by_pid: dict[int, float | None] = {}
        for pid in infos:
            state = self._pids.get(pid)
            if state is not None:
                cpu_by_pid[pid] = self._cpu_pct(state, ts)
        for r in reads:
            pid_state = self._pids.get(r.pid)
            if pid_state is None:
                continue  # vanished before /proc could be read; Phase 4 adds
                # NVML accounting-mode catch-up for these.
            job_state = self._jobs[pid_state.job_key]
            attrib = self._attribs[pid_state.job_key]
            samples.append(
                (
                    attrib,
                    ProcSample(
                        ts=ts, job_id=job_state.job.job_id, gpu_uuid=r.gpu_uuid,
                        sm_util_pct=r.sm_util_pct, mem_used_mib=r.mem_used_mib,
                        util_method=r.util_method,
                        cpu_pct=cpu_by_pid.get(r.pid),
                        rss_mib=pid_state.info.rss_mib,
                    ),
                )
            )

        # 4. Lifecycle: expire pids and close jobs not seen for > grace ticks.
        seen_pids = set(infos)
        for pid in [p for p in self._pids if p not in seen_pids]:
            del self._pids[pid]
        for key, state in list(self._jobs.items()):
            if state.last_seen < ts:
                state.missing_ticks += 1
                if state.missing_ticks > self.close_grace_ticks:
                    closed.append((state.job.job_id, state.last_seen, END_EXITED))
                    del self._jobs[key]
                    self._attribs.pop(key, None)

        return SessionUpdate(proc_samples=samples, opened_jobs=opened, closed_jobs=closed)

    # -- internals --------------------------------------------------------------

    def _resolve(self, pid: int, ts: float) -> ProcessInfo | None:
        prev = self._pids.get(pid)
        info = self.procfs.read(pid)
        if info is None:
            # Exited between NVML and /proc; keep the previous identity if any
            # so its final sample still lands on the right job.
            return prev.info if prev else None
        if prev is not None and prev.info.starttime_ticks != info.starttime_ticks:
            del self._pids[pid]  # PID reuse: a different process now
            prev = None
        if prev is None:
            self._pids[pid] = _PidState(
                info=info, job_key=(info.uid, info.pgid),
                last_cpu_ticks=info.cpu_ticks, last_ts=ts,
            )
        else:
            prev.info = info  # refresh rss/cpu; cpu delta handled in _cpu_pct
            prev.job_key = (info.uid, info.pgid)  # pgid can change (setsid)
        return info

    def _cpu_pct(self, state: _PidState, ts: float) -> float | None:
        dt = ts - state.last_ts
        ticks = state.info.cpu_ticks - state.last_cpu_ticks
        state.last_cpu_ticks = state.info.cpu_ticks
        state.last_ts = ts
        if dt <= 0:
            return None
        return max(0.0, (ticks / self.procfs.clk_tck) / dt * 100.0)

    def _create_job(self, key: tuple[int, int], members: list[ProcessInfo], ts: float) -> Job:
        uid, pgid = key
        leader = self.procfs.read(pgid)
        if leader is None or leader.uid != uid or leader.pgid != pgid:
            # Orphaned group: deterministic fallback leader.
            leader = min(members, key=lambda m: (m.starttime_ticks, m.pid))
        attrib = self.chain.attribute(leader)
        self._attribs[key] = attrib
        return Job(
            job_id=job_id_for(self.boot_id, leader.pid, leader.starttime_ticks),
            uid=attrib.uid,
            username=attrib.username,
            leader_pid=leader.pid,
            starttime_ticks=leader.starttime_ticks,
            cmdline=mask_cmdline(leader.cmdline, self.mask_patterns, self.cmdline_max_len),
            attrib_source=attrib.source,
            container_id=attrib.container_id,
            slurm_job_id=attrib.slurm_job_id,
            started_at=min(self._start_wallclock(leader.starttime_ticks), ts),
        )
