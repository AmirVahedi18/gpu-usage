"""Custom chart widget: a multi-row bar chart with a y-axis (tick labels +
gridlines), used for the per-GPU utilization/memory history on the GPUs tab.

Textual's built-in Sparkline is a single row with no axis, which is too coarse
once the chart is tall enough to be worth reading precisely. This widget
trades that simplicity for row-accurate bars (via the unicode eighth-block
characters for sub-row resolution) plus reference lines.
"""

from __future__ import annotations

from rich.text import Text

from textual.widgets import Static

# From empty to full, in eighths of a row.
_EIGHTHS = " ▁▂▃▄▅▆▇█"

# Fractions (of y_max) at which a tick label + gridline is drawn.
_TICK_FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)

# Candidate x-axis tick spacings, in seconds (== columns, since 1 column = 1s).
# The widest one that still keeps at most ~10 labeled ticks on screen wins, so
# labels stay round numbers (10s, 30s, 60s, ...) instead of crowding together.
_X_TICK_CANDIDATES = (10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)


def _pick_x_tick_interval(n_columns: int) -> int:
    for candidate in _X_TICK_CANDIDATES:
        if n_columns // candidate <= 10:
            return candidate
    return _X_TICK_CANDIDATES[-1]


class AxisChart(Static):
    """A vertical bar chart: one column per whole second of history, `height`
    rows tall, with y-axis tick labels and dotted gridlines at 0/25/50/75/100%
    of `y_max`.

    Columns are never merged or downsampled — the widget always shows exactly
    as many trailing seconds of `self.data` as fit in its current render
    width, right-aligned (most recent second in the rightmost column). Widen
    the terminal and more seconds of history appear; there is no fixed window
    length.

    The x-axis carries "seconds ago" tick labels (rightmost column is "now"),
    spaced at whatever round interval (10s, 30s, 60s, ...) keeps them legible
    for the current width.
    """

    def __init__(self, *, height: int = 10, y_max: float = 100.0, unit: str = "%",
                 color: str = "cyan", **kwargs) -> None:
        super().__init__(**kwargs)
        self.chart_height = height
        self.y_max = y_max
        self.unit = unit
        self.color = color
        self.data: list[float] = []

    def update_data(self, data: list[float]) -> None:
        self.data = data
        self.refresh()

    def render(self) -> Text:
        h = self.chart_height
        label_w = len(f"{self.y_max:.0f}{self.unit}")
        prefix_w = label_w + 2  # label + " " + "│"
        usable = max(0, self.size.width - prefix_w)

        tail = self.data[-usable:] if usable > 0 else []
        cols: list[float | None] = [None] * (usable - len(tail)) + list(tail)
        n = len(cols)

        # grid[row][col]: the glyph for that cell, or None if empty/no data yet.
        grid: list[list[str | None]] = [[None] * n for _ in range(h)]
        for col, v in enumerate(cols):
            if v is None:
                continue
            frac = 0.0 if self.y_max <= 0 else max(0.0, min(1.0, v / self.y_max))
            units = round(frac * h * 8)
            units = max(0, min(h * 8, units))
            full_rows, remainder = divmod(units, 8)
            for d in range(full_rows):
                grid[h - 1 - d][col] = "█"
            if remainder and full_rows < h:
                grid[h - 1 - full_rows][col] = _EIGHTHS[remainder]

        # distance-from-bottom -> tick value, for the rows that get a label.
        ticks = {round(f * (h - 1)): f * self.y_max for f in _TICK_FRACS} if h > 1 \
            else {0: self.y_max}

        lines = []
        for row in range(h):
            d = h - 1 - row
            if d in ticks:
                label = f"{ticks[d]:.0f}{self.unit}".rjust(label_w)
            else:
                label = " " * label_w
            is_tick_row = d in ticks
            cells = []
            for c in grid[row]:
                if c is None:
                    cells.append("[dim]┈[/]" if is_tick_row else " ")
                else:
                    cells.append(f"[{self.color}]{c}[/]")
            lines.append(f"[dim]{label}[/] [dim]│[/]{''.join(cells)}")

        # x-axis: gridline with tick marks, then a row of "Ns ago" labels
        # (rightmost column, "now", is distance 0).
        interval = _pick_x_tick_interval(n) if n > 0 else 0
        axis_chars = [
            "┬" if interval and (n - 1 - col) % interval == 0 else "─"
            for col in range(n)
        ]
        lines.append(" " * label_w + " [dim]└" + "".join(axis_chars) + "[/]")

        tick_row = [" "] * (prefix_w + n)
        if interval:
            dist = 0
            while dist < n:
                col = n - 1 - dist
                text = "now" if dist == 0 else f"{dist}s"
                start = prefix_w + col - len(text) + 1
                end = start + len(text)
                if start >= prefix_w and end <= len(tick_row):
                    tick_row[start:end] = list(text)
                dist += interval
        lines.append(f"[dim]{''.join(tick_row)}[/]")

        return Text.from_markup("\n".join(lines))
