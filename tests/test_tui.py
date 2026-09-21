"""TUI smoke tests with Textual's Pilot against a seeded database."""

import pytest

from gpusage.config import Config
from gpusage.core.metrics import MetricAccum
from gpusage.core.model import DeviceInfo, Job
from gpusage.store.writer import Store
from gpusage.tui.app import GpuSageApp
from gpusage.tui.widgets import AxisChart, LiveTable

T0_HOURS_AGO = 2


@pytest.fixture
def seeded_db(tmp_path):
    import time

    now = time.time()
    t0 = int(now // 3600 - T0_HOURS_AGO) * 3600
    store = Store(tmp_path / "usage.db")
    host = store.ensure_host("gpu01", t0)
    store.upsert_gpu(DeviceInfo("GPU-aaa", 0, "A100", 81920), host, t0)
    store.ensure_user(1001, "alice", t0)
    acc = MetricAccum()
    acc.add_segment(1800.0, 60.0, 20480.0)
    with store.tick_transaction():
        store.add_user_rollup_delta(t0, 1001, "GPU-aaa", acc, occupied_s=1800.0)
        store.add_gpu_rollup_delta(t0, "GPU-aaa", acc, occupied_s=1800.0)
        store.insert_job(
            Job("j1", 1001, "alice", 100, 1, "python train.py", "bare",
                started_at=t0, ended_at=t0 + 1800, end_reason="exited"),
            host,
        )
    store.close()
    return tmp_path / "usage.db"


@pytest.mark.asyncio
async def test_tui_views_and_keys(seeded_db):
    app = GpuSageApp(db_path=seeded_db, cfg=Config())
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.8)
        assert app.query_one("#dash-users").row_count == 1
        # only the visible tab is loaded/painted; switching tabs fills them
        assert app.query_one("#jobs-table").row_count == 0
        await pilot.press("3")
        await pilot.pause(0.5)
        assert app.query_one("#users-table").row_count == 1
        await pilot.press("2")
        await pilot.pause(0.5)
        assert app.query_one("#jobs-table").row_count == 1
        await pilot.press("4")
        await pilot.pause(0.5)
        assert len(app.query(".gpu-card")) == 1
        # each GPU card shows two axis charts: utilization and memory
        assert len(app.query(AxisChart)) == 2
        # daemon-down banner (no recent samples)
        status = app.query_one("#status-line").content
        assert "daemon down" in str(status)
        # help modal opens and closes
        await pilot.press("question_mark")
        await pilot.pause(0.1)
        assert len(app.screen_stack) == 2
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert len(app.screen_stack) == 1
        # sort + window cycling don't crash
        await pilot.press("s", "w")
        await pilot.pause(0.5)


@pytest.mark.asyncio
async def test_tui_missing_db_shows_error(tmp_path):
    app = GpuSageApp(db_path=tmp_path / "nope.db", cfg=Config())
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.8)
        assert "cannot open" in str(app.query_one("#status-line").content)


@pytest.mark.asyncio
async def test_live_table_updates_in_place_and_keeps_cursor():
    from textual.app import App

    class Host(App):
        def compose(self):
            yield LiveTable(id="t")

    app = Host()
    async with app.run_test(size=(60, 20)) as pilot:
        table = app.query_one(LiveTable)
        table.add_columns("name", "value")
        table.sync([(f"k{i}", (f"row{i}", str(i))) for i in range(10)])
        table.move_cursor(row=6)
        await pilot.pause()
        # same keys, one value changed: cursor stays, the cell is updated
        table.sync([(f"k{i}", (f"row{i}", str(i * (2 if i == 3 else 1)))) for i in range(10)])
        await pilot.pause()
        assert table.cursor_row == 6
        assert table.get_cell("k3", list(table.columns)[1]) == "6"
        # a row disappears: rebuilt, cursor follows its row key
        table.sync([(f"k{i}", (f"row{i}", str(i))) for i in range(10) if i != 2])
        await pilot.pause()
        assert table.row_count == 9
        assert table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value == "k6"
