"""User attribution: map a /proc view of a process to a lab user.

Plugins are tried in order; the first one that returns an Attribution wins.
The chain today is [system, bare]; container, MPS, and Slurm attributors
slot in ahead of `bare` in later phases without touching callers.
"""

from __future__ import annotations

from typing import Protocol

from gpusage.core.model import ATTRIB_BARE, ATTRIB_SYSTEM, Attribution, ProcessInfo


class Attributor(Protocol):
    def attribute(self, proc: ProcessInfo) -> Attribution | None: ...


class SystemAttributor:
    """System accounts (Xorg, persistenced, ...) get the 'system' source so
    leaderboards can exclude them; they are still recorded."""

    def __init__(self, system_uid_max: int = 999) -> None:
        self.system_uid_max = system_uid_max

    def attribute(self, proc: ProcessInfo) -> Attribution | None:
        if proc.uid <= self.system_uid_max:
            return Attribution(uid=proc.uid, username=proc.username, source=ATTRIB_SYSTEM)
        return None


class BareAttributor:
    """Fallback: the process's real uid is the user. Always matches."""

    def attribute(self, proc: ProcessInfo) -> Attribution | None:
        return Attribution(uid=proc.uid, username=proc.username, source=ATTRIB_BARE)


class AttributionChain:
    def __init__(self, attributors: list[Attributor]) -> None:
        self.attributors = attributors

    def attribute(self, proc: ProcessInfo) -> Attribution:
        for a in self.attributors:
            result = a.attribute(proc)
            if result is not None:
                return result
        raise AssertionError("BareAttributor must terminate the chain")


def default_chain(system_uid_max: int = 999) -> AttributionChain:
    return AttributionChain([SystemAttributor(system_uid_max), BareAttributor()])
