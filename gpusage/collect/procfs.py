"""/proc reading with a configurable root so tests can use a fake tree.

Process identity is (pid, starttime_ticks, boot_id): starttime is field 22 of
/proc/<pid>/stat, immune to PID reuse within a boot; boot_id disambiguates
across reboots.
"""

from __future__ import annotations

import os
import pwd
from pathlib import Path

from gpusage.core.model import ProcessInfo


class ProcFS:
    def __init__(self, root: Path = Path("/proc")) -> None:
        self.root = root
        self.clk_tck: int = os.sysconf("SC_CLK_TCK")
        self._page_mib: float = os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)

    def boot_id(self) -> str:
        return (self.root / "sys/kernel/random/boot_id").read_text().strip()

    def read(self, pid: int) -> ProcessInfo | None:
        """Point-in-time view of a pid; None if it vanished or is unreadable."""
        base = self.root / str(pid)
        try:
            stat = (base / "stat").read_text()
            status = (base / "status").read_text()
            cmdline_raw = (base / "cmdline").read_bytes()
            statm = (base / "statm").read_text()
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
            return None
        try:
            cgroup = (base / "cgroup").read_text().splitlines()[0]
        except (OSError, IndexError):
            cgroup = ""

        # comm may contain spaces and parentheses; parse after the *last* ')'.
        rpar = stat.rindex(")")
        comm = stat[stat.index("(") + 1 : rpar]
        fields = stat[rpar + 2 :].split()
        ppid = int(fields[1])
        pgid = int(fields[2])
        sid = int(fields[3])
        utime = int(fields[11])
        stime = int(fields[12])
        starttime = int(fields[19])

        uid = None
        for line in status.splitlines():
            if line.startswith("Uid:"):
                uid = int(line.split()[1])  # real uid
                break
        if uid is None:
            return None

        cmdline = cmdline_raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        if not cmdline:
            cmdline = f"[{comm}]"

        rss_pages = int(statm.split()[1])

        return ProcessInfo(
            pid=pid,
            starttime_ticks=starttime,
            ppid=ppid,
            pgid=pgid,
            sid=sid,
            uid=uid,
            username=self.username(uid),
            cmdline=cmdline,
            cgroup=cgroup,
            cpu_ticks=utime + stime,
            rss_mib=rss_pages * self._page_mib,
        )

    def username(self, uid: int) -> str:
        try:
            return pwd.getpwuid(uid).pw_name
        except KeyError:
            return f"uid{uid}"
