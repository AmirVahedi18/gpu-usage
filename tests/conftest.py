import shutil
from pathlib import Path

import pytest

from gpusage.collect.procfs import ProcFS

BOOT_ID = "11111111-2222-3333-4444-555555555555"
BTIME = 1_750_000_000


class FakeProcTree:
    """Builds a /proc-shaped directory tree for ProcFS."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "sys/kernel/random").mkdir(parents=True)
        (root / "sys/kernel/random/boot_id").write_text(BOOT_ID + "\n")
        (root / "stat").write_text(f"btime {BTIME}\n")

    def add(
        self,
        pid: int,
        uid: int = 1001,
        ppid: int = 1,
        pgid: int | None = None,
        sid: int | None = None,
        starttime: int = 1000,
        cmdline: str = "python train.py",
        comm: str = "python",
        cpu_ticks: int = 0,
        rss_pages: int = 25600,  # 100 MiB at 4k pages
    ) -> None:
        pgid = pid if pgid is None else pgid
        sid = pid if sid is None else sid
        d = self.root / str(pid)
        d.mkdir(exist_ok=True)
        after_comm = (
            f"S {ppid} {pgid} {sid} 0 -1 0 0 0 0 0 "
            f"{cpu_ticks} 0 0 0 20 0 1 0 {starttime} 100000 {rss_pages}"
        )
        (d / "stat").write_text(f"{pid} ({comm}) {after_comm}\n")
        (d / "status").write_text(f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
        (d / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode() + b"\0")
        (d / "statm").write_text(f"50000 {rss_pages} 100 0 0 0 0\n")
        (d / "cgroup").write_text("0::/user.slice/user-1001.slice/session-3.scope\n")

    def set_cpu_ticks(self, pid: int, cpu_ticks: int) -> None:
        stat = (self.root / str(pid) / "stat").read_text()
        rpar = stat.rindex(")")
        fields = stat[rpar + 2 :].split()
        fields[11] = str(cpu_ticks)
        (self.root / str(pid) / "stat").write_text(f"{stat[:rpar + 1]} {' '.join(fields)}\n")

    def remove(self, pid: int) -> None:
        shutil.rmtree(self.root / str(pid))


@pytest.fixture
def fake_proc(tmp_path) -> FakeProcTree:
    return FakeProcTree(tmp_path / "proc")


@pytest.fixture
def procfs(fake_proc) -> ProcFS:
    return ProcFS(root=fake_proc.root)
