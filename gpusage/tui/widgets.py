"""Custom widgets.

AxisChart: a multi-row bar chart with a y-axis (tick labels + gridlines), used
for the per-GPU utilization/memory history on the GPUs tab. Textual's built-in
Sparkline is a single row with no axis, which is too coarse once the chart is
tall enough to be worth reading precisely. This widget trades that simplicity
for row-accurate bars (via the unicode eighth-block characters for sub-row
resolution) plus reference lines.

LiveTable: a DataTable that is re-synced every refresh by touching only the
cells that changed.
"""

from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text

from textual.widgets import DataTable, Static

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


class LiveTable(DataTable):
    """A DataTable fed a full snapshot of rows on every refresh.

    ``sync`` updates only the cells that changed when the row keys are the
    same as last time (the common case: numbers ticking up), and otherwise
    rebuilds while keeping the cursor on the same row. Either way the view
    does not jump back to the top every second, and an unchanged table costs
    no repaint at all.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._synced: dict[str, Sequence] = {}

    def sync(self, rows: list[tuple[str, Sequence]]) -> None:
        keys = [k for k, _ in rows]
        if keys and keys == list(self._synced):
            columns = list(self.columns)
            for key, cells in rows:
                prev = self._synced[key]
                for col, (old, new) in enumerate(zip(prev, cells)):
                    if old != new:
                        self.update_cell(key, columns[col], new, update_width=True)
        else:
            cursor_key = None
            if self.row_count:
                cursor_key = self.coordinate_to_cell_key(self.cursor_coordinate).row_key.value
            self.clear()
            for key, cells in rows:
                self.add_row(*cells, key=key)
            if cursor_key in keys:
                self.move_cursor(row=keys.index(cursor_key))
        self._synced = dict(rows)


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

        # heights[col]: filled height in eighths of a row, or None if no data yet.
        full = h * 8
        heights: list[int | None] = []
        for v in cols:
            if v is None:
                heights.append(None)
                continue
            frac = 0.0 if self.y_max <= 0 else max(0.0, min(1.0, v / self.y_max))
            heights.append(max(0, min(full, round(frac * full))))

        # distance-from-bottom -> tick value, for the rows that get a label.
        ticks = {round(f * (h - 1)): f * self.y_max for f in _TICK_FRACS} if h > 1 \
            else {0: self.y_max}

        # Built as Text runs (consecutive same-style cells merged) rather than
        # per-cell markup, which made each repaint ~10x slower.
        text = Text()
        bar_style, grid_style = self.color, "dim"
        for row in range(h):
            d = h - 1 - row
            is_tick_row = d in ticks
            label = f"{ticks[d]:.0f}{self.unit}".rjust(label_w) if is_tick_row else " " * label_w
            text.append(label, "dim")
            text.append(" ")
            text.append("│", "dim")
            run_style: str | None = None
            run: list[str] = []
            for units in heights:
                filled = 0 if units is None else units - d * 8
                if filled <= 0:
                    glyph, style = ("┈", grid_style) if is_tick_row else (" ", None)
                else:
                    glyph, style = _EIGHTHS[min(8, filled)], bar_style
                if style != run_style and run:
                    text.append("".join(run), run_style)
                    run = []
                run_style = style
                run.append(glyph)
            if run:
                text.append("".join(run), run_style)
            text.append("\n")

        # x-axis: gridline with tick marks, then a row of "Ns ago" labels
        # (rightmost column, "now", is distance 0).
        interval = _pick_x_tick_interval(n) if n > 0 else 0
        axis_chars = [
            "┬" if interval and (n - 1 - col) % interval == 0 else "─"
            for col in range(n)
        ]
        text.append(" " * label_w + " ")
        text.append("└" + "".join(axis_chars), "dim")
        text.append("\n")

        tick_row = [" "] * (prefix_w + n)
        if interval:
            dist = 0
            while dist < n:
                col = n - 1 - dist
                label = "now" if dist == 0 else f"{dist}s"
                start = prefix_w + col - len(label) + 1
                end = start + len(label)
                if start >= prefix_w and end <= len(tick_row):
                    tick_row[start:end] = list(label)
                dist += interval
        text.append("".join(tick_row), "dim")
        return text
