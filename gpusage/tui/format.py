"""Small formatting helpers shared by TUI widgets."""

from __future__ import annotations

# Fixed categorical palette; a user's color follows uid and never changes with
# filtering or sort order.
USER_COLORS = [
    "bright_cyan", "bright_magenta", "bright_green", "bright_yellow",
    "bright_blue", "orange3", "medium_purple1", "turquoise2",
]


def user_color(uid: int) -> str:
    return USER_COLORS[uid % len(USER_COLORS)]


def user_chip(uid: int, username: str) -> str:
    return f"[{user_color(uid)}]●[/] {username}"


def meter(frac: float, width: int = 18) -> str:
    """Utilization/memory meter with htop-style thresholds."""
    frac = max(0.0, min(1.0, frac))
    filled = round(frac * width)
    color = "green" if frac < 0.5 else ("yellow" if frac < 0.85 else "red")
    return f"[{color}]{'█' * filled}[/][dim]{'·' * (width - filled)}[/]"


def hbar(frac: float, width: int, color: str) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = round(frac * width)
    return f"[{color}]{'█' * filled}[/]" + " " * (width - filled)


def hours(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds / 3600:.1f}"


def pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.0f}%"


def gib(mib: float | None) -> str:
    return "-" if mib is None else f"{mib / 1024:.1f}G"


def downsample(values: list[float], buckets: int) -> list[float]:
    """Mean-pool a series to at most `buckets` points."""
    if len(values) <= buckets or buckets <= 0:
        return values
    size = len(values) / buckets
    out = []
    for i in range(buckets):
        chunk = values[int(i * size) : max(int((i + 1) * size), int(i * size) + 1)]
        out.append(sum(chunk) / len(chunk))
    return out
