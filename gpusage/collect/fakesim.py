"""Simulated GPU workload for `gpusaged run --fake` (demo/dev on machines
without GPUs).

Simulated GPU processes are attached to *real* pids from /proc (preferring
user-owned, long-lived ones), so attribution, job grouping, and the TUI all
exercise the production code paths.
"""

from __future__ import annotations

import random
from pathlib import Path

from gpusage.collect.nvml import FakeDevice, FakeNvml, FakeProc
from gpusage.core.model import DeviceInfo


class SimNvml(FakeNvml):
    def __init__(self, num_gpus: int = 4, proc_root: Path = Path("/proc"), seed: int = 7):
        self.rng = random.Random(seed)
        self.proc_root = proc_root
        devices = [
            FakeDevice(
                DeviceInfo(f"GPU-SIM-{i:04d}", i, "Simulated A100-80G", 81920)
            )
            for i in range(num_gpus)
        ]
        super().__init__(devices)

    def advance(self, ts: float) -> None:
        for dev in self._devices.values():
            # drop dead pids
            dev.procs = [p for p in dev.procs if (self.proc_root / str(p.pid)).exists()]
            # random walk existing procs
            for p in dev.procs:
                p.sm_util_pct = min(100.0, max(0.0, p.sm_util_pct + self.rng.gauss(0, 6)))
                p.mem_used_mib = min(
                    78000.0, max(512.0, p.mem_used_mib + self.rng.gauss(0, 200))
                )
            # occasionally start or stop a workload
            if self.rng.random() < 0.03 and len(dev.procs) < 3:
                pid = self._pick_pid(exclude={p.pid for p in dev.procs})
                if pid is not None:
                    dev.procs.append(
                        FakeProc(
                            pid=pid,
                            mem_used_mib=self.rng.uniform(2000, 60000),
                            sm_util_pct=self.rng.uniform(10, 95),
                        )
                    )
            elif self.rng.random() < 0.01 and dev.procs:
                dev.procs.pop(self.rng.randrange(len(dev.procs)))
            dev.util_pct = min(100.0, sum(p.sm_util_pct for p in dev.procs))

    def _pick_pid(self, exclude: set[int]) -> int | None:
        pids = [
            int(d.name)
            for d in self.proc_root.iterdir()
            if d.name.isdigit() and int(d.name) not in exclude
        ]
        self.rng.shuffle(pids)
        for pid in pids[:200]:
            try:
                uid = (self.proc_root / str(pid)).stat().st_uid
            except OSError:
                continue
            if uid >= 1000:
                return pid
        return pids[0] if pids else None
