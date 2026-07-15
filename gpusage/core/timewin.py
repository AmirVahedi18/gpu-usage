"""Report time windows: presets, custom ranges, all-time.

Windows are half-open [start, end) in epoch seconds, UTC internally; custom
date specs are interpreted in local time (that is what users mean by a date).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta

DAY = 86400.0

PRESET_DAYS = {
    "1w": 7,
    "2w": 14,
    "3w": 21,
    "4w": 28,
    "6w": 42,
    "8w": 56,
    "12w": 84,
}

# Cycle order for the TUI window picker.
PRESET_ORDER = ["1w", "2w", "3w", "4w", "6w", "8w", "12w", "all"]


@dataclass(frozen=True)
class TimeWindow:
    start: float | None  # None = all time
    end: float
    label: str

    def contains(self, ts: float) -> bool:
        return (self.start is None or ts >= self.start) and ts < self.end

    def duration_s(self, first_data_ts: float | None = None) -> float:
        """Window length; for all-time windows, measured from first data."""
        start = self.start
        if start is None:
            start = first_data_ts if first_data_ts is not None else self.end
        return max(0.0, self.end - start)


def _local_midnight(d: date) -> float:
    return datetime(d.year, d.month, d.day).timestamp()


def resolve(spec: str, now: float | None = None) -> TimeWindow:
    """Parse a window spec: '4w', 'all', or 'YYYY-MM-DD..YYYY-MM-DD' (end inclusive)."""
    now = time.time() if now is None else now
    spec = spec.strip().lower()
    if spec == "all":
        return TimeWindow(start=None, end=now, label="All time")
    if spec in PRESET_DAYS:
        days = PRESET_DAYS[spec]
        return TimeWindow(start=now - days * DAY, end=now, label=f"Last {spec}")
    if ".." in spec:
        start_s, _, end_s = spec.partition("..")
        start_d = date.fromisoformat(start_s.strip())
        end_d = date.fromisoformat(end_s.strip())
        if end_d < start_d:
            raise ValueError(f"window end before start: {spec!r}")
        return TimeWindow(
            start=_local_midnight(start_d),
            end=_local_midnight(end_d + timedelta(days=1)),
            label=f"{start_d.isoformat()}..{end_d.isoformat()}",
        )
    raise ValueError(
        f"bad window spec {spec!r}: expected one of {', '.join(PRESET_ORDER)} "
        "or YYYY-MM-DD..YYYY-MM-DD"
    )


def fmt_ts(ts: float | None) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d{h:02d}h"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"
