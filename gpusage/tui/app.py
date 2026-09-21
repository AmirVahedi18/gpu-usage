"""The gpusage TUI: dashboard, jobs, users, GPUs — over the same Reader as
the CLI.

Data loading runs in a worker thread (a fresh read-only SQLite connection per
refresh; connections are not shared across threads); the UI thread only
paints. Live views refresh on a timer whose period is
``cfg.tui_refresh_interval_s`` (default 1s), configurable via
``tui_refresh_interval_s`` in the config file or ``--refresh`` on the CLI.

To keep an idle dashboard cheap: at most one load runs at a time (a tick that
arrives mid-load is folded into one follow-up load), each load fetches only
what the visible tab shows, and only the visible tab is repainted — tables
update in place, cell by cell.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, Static
from textual.widgets import TabbedContent, TabPane

from gpusage.config import Config
from gpusage.core.timewin import PRESET_ORDER, TimeWindow, fmt_duration, fmt_ts, resolve
from gpusage.store.reader import (
    GpuReport, JobRow, LiveDevice, LiveProc, Reader, SchemaMismatch, UserReport,
)
from gpusage.tui.format import (
    gib, hbar, hours, meter, pct, resample_1hz, user_chip, user_color,
)
from gpusage.tui.widgets import AxisChart, LiveTable

SORT_CYCLE = [
    ("gpu_hours", "GPU-h", lambda r: -r.residency_s),
    ("utilized", "utilized", lambda r: -r.utilized_s),
    ("gb_hours", "GB-h", lambda r: -r.gb_s),
    ("efficiency", "efficiency", lambda r: -(r.efficiency or -1)),
    ("jobs", "jobs", lambda r: -r.jobs_total),
    ("recent", "recent", lambda r: -(r.last_active or 0)),
    ("user", "user", lambda r: r.username.lower()),
]

CHART_HEIGHT = 10  # rows per GPU-card diagram (util, memory)
# How much 1s-resolution history to buffer per GPU. The chart only ever shows
# as many trailing seconds as fit the terminal width, but we keep enough
# buffered for very wide terminals.
CHART_HISTORY_S = 900


# What each tab needs loaded (the status line always gets live + coverage).
TAB_NEEDS = {
    "tab-dashboard": {"users"},
    "tab-jobs": {"jobs"},
    "tab-users": {"users"},
    "tab-gpus": {"gpus"},
}


@dataclass
class Bundle:
    """Everything one refresh gathered, assembled off the UI thread. Sections
    the visible tab does not need are None (not loaded)."""

    window: TimeWindow
    coverage: float
    live: tuple[float, list[LiveDevice], list[LiveProc]] | None
    users: list[UserReport] | None = None
    gpus: list[GpuReport] | None = None
    jobs: list[JobRow] | None = None
    gpu_sparks: dict[str, list[float]] = field(default_factory=dict)
    gpu_mem_sparks: dict[str, list[float]] = field(default_factory=dict)
    window_s: float = 0.0
    error: str | None = None
    selection: tuple = ()  # (window spec, running-only) the data was loaded for


class HelpScreen(ModalScreen[None]):
    HELP = """\
[b]gpusage — keys[/b]

 [b]1-4[/b]  switch view (Dashboard / Jobs / Users / GPUs)
 [b]w[/b]    cycle time window (1w → 12w → all)
 [b]s[/b]    cycle sort column (Users view)
 [b]/[/b]    filter jobs (substring or regex)
 [b]r[/b]    toggle running-only (Jobs view)
 [b]e[/b]    export Users view as CSV
 [b]?[/b]    this help
 [b]q[/b]    quit

Metrics: [b]GPU-h[/b] = residency hours (a process held the GPU);
[b]utilized[/b] = Σ util×Δt; [b]eff[/b] = utilized ÷ residency.
All values are computed from past samples only.\
"""

    def compose(self) -> ComposeResult:
        yield Static(self.HELP, id="help-body")

    def on_key(self) -> None:
        self.dismiss()


class GpuSageApp(App):
    TITLE = "gpusage"

    CSS = """
    #help-body {
        width: 64; padding: 1 2; border: round $accent;
        background: $surface; margin: 4 8;
    }
    .gpu-card {
        border: round $primary-darken-1; padding: 0 1; margin: 0 1 1 1;
        height: auto;
    }
    .gpu-card .chart-label { color: $text-muted; margin: 1 0 0 0; }
    .gpu-card AxisChart { height: auto; margin: 0 0 0 0; }
    #dash-users-title, .section-title { color: $text-muted; margin: 0 1; }
    DataTable { height: 1fr; }
    #jobs-filter { margin: 0 1; }
    #topbar { dock: top; height: auto; }
    #status-line {
        /* A persistent bar just under the header, above the tabs — pinned by
           the docked #topbar, so it is always visible without scrolling. */
        height: 1;
        padding: 0 1;
        color: $text;
        background: $boost;
    }
    """

    BINDINGS = [
        Binding("1", "tab('tab-dashboard')", "Dash", show=True),
        Binding("2", "tab('tab-jobs')", "Jobs", show=True),
        Binding("3", "tab('tab-users')", "Users", show=True),
        Binding("4", "tab('tab-gpus')", "GPUs", show=True),
        Binding("w", "cycle_window", "Window"),
        Binding("s", "cycle_sort", "Sort"),
        Binding("slash", "focus_filter", "Filter", key_display="/"),
        Binding("r", "toggle_running", "Running"),
        Binding("e", "export_csv", "Export"),
        Binding("question_mark", "help", "Help", key_display="?"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, db_path: Path, cfg: Config) -> None:
        super().__init__()
        self.db_path = db_path
        self.cfg = cfg
        self.window_idx = PRESET_ORDER.index("4w")
        self.sort_idx = 0
        self.running_only = False
        self.filter_text = ""
        self.bundle: Bundle | None = None
        self._mounted_tables = False  # columns exist (on_mount done)
        self._loading = False
        self._reload = False
        self._gpu_hist: dict[str, tuple[Static, Static, AxisChart, Static, AxisChart]] = {}

    # -- layout -----------------------------------------------------------------

    def compose(self) -> ComposeResult:
        # Header + status bar together in one docked container, so the status
        # line is pinned at the very top and never scrolls out of view.
        with Vertical(id="topbar"):
            yield Header(show_clock=True)
            yield Static("connecting…", id="status-line")
        with TabbedContent(initial="tab-dashboard"):
            with TabPane("Dashboard", id="tab-dashboard"):
                with VerticalScroll(id="dash-scroll"):
                    yield Static("GPUs (live)", classes="section-title")
                    yield Static(id="dash-gpus-box")
                    yield Static("Top users in window", id="dash-users-title",
                                 classes="section-title")
                    yield LiveTable(id="dash-users")
            with TabPane("Jobs", id="tab-jobs"):
                yield Input(placeholder="filter: user or command (regex ok) — press /",
                            id="jobs-filter")
                yield LiveTable(id="jobs-table")
            with TabPane("Users", id="tab-users"):
                yield LiveTable(id="users-table")
            with TabPane("GPUs", id="tab-gpus"):
                yield VerticalScroll(id="gpus-scroll")
        yield Footer()

    def on_mount(self) -> None:
        dash = self.query_one("#dash-users", LiveTable)
        dash.add_columns("User", "GPU-h", "", "Utilized", "Eff", "GB-h", "Jobs")
        dash.cursor_type = "row"
        jobs = self.query_one("#jobs-table", LiveTable)
        jobs.add_columns("User", "State", "PID", "Started", "Runtime", "GPUs",
                         "GPU-h", "GB-h", "Util", "Peak mem", "Command")
        jobs.cursor_type = "row"
        jobs.zebra_stripes = True
        users = self.query_one("#users-table", LiveTable)
        users.add_columns("User", "GPU-h", "", "Utilized", "Eff", "GB-h",
                          "Avg util", "Peak util", "Avg mem", "Peak mem",
                          "Jobs", "Active", "Runtime", "Last active")
        users.cursor_type = "row"
        users.zebra_stripes = True
        self._mounted_tables = True
        self.set_interval(self.cfg.tui_refresh_interval_s, self.refresh_data)
        self.refresh_data()

    # -- data loading (worker thread) ---------------------------------------------

    @property
    def active_tab(self) -> str:
        return self.query_one(TabbedContent).active or "tab-dashboard"

    def refresh_data(self) -> None:
        """Start a load unless one is running; then just ask for one more
        right after it, so slow loads never stack up threads."""
        if self._loading:
            self._reload = True
            return
        self._loading = True
        self._load(PRESET_ORDER[self.window_idx], self.running_only, self.active_tab)

    @work(thread=True)
    def _load(self, window_spec: str, running_only: bool, tab: str) -> None:
        window = resolve(window_spec)
        needs = TAB_NEEDS.get(tab, set())
        selection = (window_spec, running_only)
        try:
            reader = Reader.open(self.db_path)
        except SchemaMismatch as e:
            self.call_from_thread(self._apply, Bundle(window, 0.0, None, error=str(e)))
            return
        except Exception as e:
            self.call_from_thread(
                self._apply,
                Bundle(window, 0.0, None,
                       error=f"cannot open {self.db_path}: {e} — "
                             "set GPUSAGE_DB (or --db) to the daemon account's database"),
            )
            return
        try:
            first = reader.first_data_ts()
            bundle = Bundle(
                window=window,
                coverage=reader.coverage(window),
                live=reader.live_snapshot(max_age_s=self.cfg.sample_interval_s * 3),
                window_s=window.duration_s(first_data_ts=first),
                selection=selection,
            )
            if "users" in needs:
                bundle.users = reader.user_reports(window)
            if "jobs" in needs:
                bundle.jobs = reader.jobs(window, running=running_only or None, limit=300)
            if "gpus" in needs:
                bundle.gpus = reader.gpu_reports(window)
                now_i = int(time.time())
                since_i = now_i - CHART_HISTORY_S
                until_i = now_i + 1
                series = reader.gpu_series(since_i, until_i)
                for g in bundle.gpus:
                    raw = series.get(g.gpu_uuid, [])
                    util_pairs = [(ts, u) for ts, u, _ in raw]
                    mem_pairs = [
                        (ts, (m / g.mem_total_mib * 100.0) if g.mem_total_mib else 0.0)
                        for ts, _, m in raw
                    ]
                    bundle.gpu_sparks[g.gpu_uuid] = resample_1hz(util_pairs, since_i, until_i)
                    bundle.gpu_mem_sparks[g.gpu_uuid] = resample_1hz(mem_pairs, since_i, until_i)
        except Exception as e:
            bundle = Bundle(window, 0.0, None, error=str(e))
        finally:
            reader.close()
        self.call_from_thread(self._apply, bundle)

    # -- painting (UI thread) --------------------------------------------------------

    def _apply(self, bundle: Bundle) -> None:
        self._loading = False
        prev = self.bundle
        if bundle.error is None and prev is not None and prev.selection == bundle.selection:
            # Keep sections this load skipped, so switching tabs paints the
            # last known data (same window/filter) instantly while the fresh
            # load runs.
            for name in ("users", "gpus", "jobs"):
                if getattr(bundle, name) is None:
                    setattr(bundle, name, getattr(prev, name))
            if not bundle.gpu_sparks:
                bundle.gpu_sparks = prev.gpu_sparks
                bundle.gpu_mem_sparks = prev.gpu_mem_sparks
        self.bundle = bundle
        try:
            self._paint(bundle)
        finally:
            if self._reload:
                self._reload = False
                self.refresh_data()

    def _paint(self, bundle: Bundle) -> None:
        status = self.query_one("#status-line", Static)
        daemon = "[green]● daemon live[/]" if bundle.live else "[red]○ daemon down[/]"
        sort_label = SORT_CYCLE[self.sort_idx][1]
        # The daemon/window line is always shown; on error we keep it and append
        # the reason, so the status bar never goes blank.
        line = (
            f"{daemon}  window: [b]{bundle.window.label}[/b]"
            f"  coverage: {bundle.coverage:.1%}  sort: {sort_label}"
            f"{'  [yellow]running-only[/]' if self.running_only else ''}"
        )
        if bundle.error:
            status.update(f"{daemon}  window: [b]{bundle.window.label}[/b]  "
                          f"[red]⚠ {bundle.error}[/]")
            return
        status.update(line)
        self._paint_tab(bundle, self.active_tab)

    def _paint_tab(self, b: Bundle, tab: str) -> None:
        if tab == "tab-dashboard":
            self._paint_dashboard(b)
        elif tab == "tab-jobs":
            self._paint_jobs(b)
        elif tab == "tab-users":
            self._paint_users(b)
        elif tab == "tab-gpus":
            self._paint_gpus(b)

    def _paint_dashboard(self, b: Bundle) -> None:
        box = self.query_one("#dash-gpus-box", Static)
        if b.live is None:
            box.update("[dim]no live data — daemon is not running; "
                       "historical views still work[/]")
        else:
            _, devices, procs = b.live
            by_gpu: dict[int, list[LiveProc]] = {}
            for p in procs:
                by_gpu.setdefault(p.gpu_idx, []).append(p)
            lines = []
            for d in devices:
                mem_frac = d.mem_used_mib / d.mem_total_mib if d.mem_total_mib else 0
                users = " ".join(
                    user_chip(p.uid, p.username)
                    for p in {p.uid: p for p in by_gpu.get(d.idx, [])}.values()
                )
                temp = f"{d.temp_c:.0f}°C" if d.temp_c is not None else "-"
                power = f"{d.power_w:.0f}W" if d.power_w is not None else "-"
                lines.append(
                    f"[b]GPU{d.idx}[/b] {d.name[:22]:<22} "
                    f"util {meter(d.util_pct / 100)} {d.util_pct:3.0f}%  "
                    f"mem {meter(mem_frac)} {d.mem_used_mib / 1024:5.1f}/"
                    f"{d.mem_total_mib / 1024:.0f}G  {temp} {power}  {users}"
                )
            box.update("\n".join(lines))

        if b.users is None:
            return
        top = sorted(b.users, key=lambda r: -r.residency_s)[:8]
        max_h = max((r.residency_s for r in top), default=0) or 1
        self.query_one("#dash-users", LiveTable).sync([
            (str(r.uid), (
                user_chip(r.uid, r.username),
                hours(r.residency_s),
                hbar(r.residency_s / max_h, 20, user_color(r.uid)),
                hours(r.utilized_s),
                "-" if r.efficiency is None else f"{r.efficiency:.0%}",
                f"{r.gb_s / 3600:.0f}",
                str(r.jobs_total),
            ))
            for r in top
        ])

    def _paint_jobs(self, b: Bundle) -> None:
        if b.jobs is None:
            return
        rows = b.jobs
        if self.filter_text:
            try:
                pattern = re.compile(self.filter_text, re.IGNORECASE)
                rows = [j for j in rows
                        if pattern.search(j.cmdline) or pattern.search(j.username)]
            except re.error:
                needle = self.filter_text.lower()
                rows = [j for j in rows
                        if needle in j.cmdline.lower() or needle in j.username.lower()]
        out = []
        for j in rows:
            running = j.ended_at is None
            state = "[green]run[/]" if running else f"[dim]{j.end_reason}[/]"
            pid = str(j.leader_pid) if running else "-"
            gpu_h = "-" if j.residency_s is None else hours(j.residency_s)
            gb_h = "-" if j.gb_s is None else f"{j.gb_s / 3600:.1f}"
            out.append((j.job_id, (
                user_chip(j.uid, j.username), state, pid, fmt_ts(j.started_at),
                fmt_duration(j.runtime_s), j.gpus or "-", gpu_h, gb_h,
                pct(j.avg_util_pct), gib(j.peak_mem_mib), j.cmdline[:70],
            )))
        self.query_one("#jobs-table", LiveTable).sync(out)

    def _paint_users(self, b: Bundle) -> None:
        if b.users is None:
            return
        rows = sorted(b.users, key=SORT_CYCLE[self.sort_idx][2])
        max_h = max((r.residency_s for r in rows), default=0) or 1
        self.query_one("#users-table", LiveTable).sync([
            (str(r.uid), (
                user_chip(r.uid, r.username),
                hours(r.residency_s),
                hbar(r.residency_s / max_h, 16, user_color(r.uid)),
                hours(r.utilized_s),
                "-" if r.efficiency is None else f"{r.efficiency:.0%}",
                f"{r.gb_s / 3600:.0f}",
                pct(r.avg_util_pct), pct(r.peak_util_pct),
                gib(r.avg_mem_mib), gib(r.peak_mem_mib),
                str(r.jobs_total), str(r.jobs_active),
                fmt_duration(r.runtime_total_s),
                fmt_ts(r.last_active)[:10] if r.last_active else "-",
            ))
            for r in rows
        ])

    def _paint_gpus(self, b: Bundle) -> None:
        if b.gpus is None:
            return
        scroll = self.query_one("#gpus-scroll", VerticalScroll)
        for g in b.gpus:
            if g.gpu_uuid not in self._gpu_hist:
                text = Static(classes="gpu-card-text")
                util_label = Static(classes="chart-label")
                util_chart = AxisChart(height=CHART_HEIGHT, y_max=100.0, unit="%",
                                        color="cyan")
                mem_label = Static(classes="chart-label")
                mem_chart = AxisChart(height=CHART_HEIGHT, y_max=100.0, unit="%",
                                       color="magenta")
                card = VerticalScroll(
                    text, util_label, util_chart, mem_label, mem_chart,
                    classes="gpu-card",
                )
                card.can_focus = False
                scroll.mount(card)
                self._gpu_hist[g.gpu_uuid] = (text, util_label, util_chart, mem_label, mem_chart)
            text, util_label, util_chart, mem_label, mem_chart = self._gpu_hist[g.gpu_uuid]
            occ = f"{g.occupied_s / b.window_s:.0%}" if b.window_s > 0 else "-"
            mig = " [cyan](MIG)[/]" if g.is_mig else ""
            text.update(
                f"[b]GPU{g.idx}[/b] {g.name}{mig}  "
                f"occupancy [b]{occ}[/b]  avg util {pct(g.avg_util_pct)}  "
                f"peak {pct(g.peak_util_pct)}  avg mem {gib(g.avg_mem_mib)}  "
                f"peak {gib(g.peak_mem_mib)}"
            )
            util_label.update("util % (1s per column):")
            util_chart.update_data(b.gpu_sparks.get(g.gpu_uuid, []))
            mem_label.update("mem % (1s per column):")
            mem_chart.update_data(b.gpu_mem_sparks.get(g.gpu_uuid, []))

    # -- actions --------------------------------------------------------------------

    def action_tab(self, pane: str) -> None:
        self.query_one(TabbedContent).active = pane

    def action_cycle_window(self) -> None:
        self.window_idx = (self.window_idx + 1) % len(PRESET_ORDER)
        self.refresh_data()

    def action_cycle_sort(self) -> None:
        self.sort_idx = (self.sort_idx + 1) % len(SORT_CYCLE)
        if self.bundle:
            self._paint(self.bundle)

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        # Paint what we have for the new tab at once, then fetch fresh data.
        if not self._mounted_tables:
            return
        if self.bundle and self.bundle.error is None:
            self._paint_tab(self.bundle, self.active_tab)
        self.refresh_data()

    def action_toggle_running(self) -> None:
        self.running_only = not self.running_only
        self.refresh_data()

    def action_focus_filter(self) -> None:
        self.query_one(TabbedContent).active = "tab-jobs"
        self.query_one("#jobs-filter", Input).focus()

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_export_csv(self) -> None:
        from dataclasses import asdict

        from gpusage.cli.render import _csv

        label = PRESET_ORDER[self.window_idx]
        try:
            reader = Reader.open(self.db_path)
            try:
                users = reader.user_reports(resolve(label))
            finally:
                reader.close()
        except Exception as e:
            self.notify(str(e), title="CSV export failed", severity="error")
            return
        dest = Path.cwd() / f"gpusage-users-{label}.csv"
        dest.write_text(_csv([asdict(r) for r in users]) + "\n")
        self.notify(f"exported {dest}", title="CSV export")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "jobs-filter":
            self.filter_text = event.value
            if self.bundle:
                self._paint_jobs(self.bundle)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "jobs-filter":
            self.query_one("#jobs-table", LiveTable).focus()

    def on_key(self, event) -> None:
        # Escape leaves the filter input so app-level keys work again.
        if event.key == "escape" and isinstance(self.focused, Input):
            self.query_one("#jobs-table", LiveTable).focus()
            event.stop()
