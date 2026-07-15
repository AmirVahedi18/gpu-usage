import pytest

from gpusage.core.timewin import DAY, fmt_duration, resolve


NOW = 1_750_000_000.0


class TestResolve:
    def test_preset(self):
        w = resolve("4w", now=NOW)
        assert w.end == NOW
        assert w.start == NOW - 28 * DAY
        assert w.contains(NOW - 1)
        assert not w.contains(NOW)  # half-open end

    def test_all_time(self):
        w = resolve("all", now=NOW)
        assert w.start is None
        assert w.contains(0.0)
        assert w.duration_s(first_data_ts=NOW - 100) == 100

    def test_custom_range_end_inclusive(self):
        w = resolve("2026-01-01..2026-01-07", now=NOW)
        assert w.start is not None
        # 7 full local days
        assert w.end - w.start == pytest.approx(7 * DAY, abs=DAY / 6)  # DST slack

    def test_custom_range_inverted_rejected(self):
        with pytest.raises(ValueError):
            resolve("2026-02-01..2026-01-01")

    def test_garbage_rejected(self):
        with pytest.raises(ValueError):
            resolve("5 weeks ago")


class TestFmtDuration:
    def test_scales(self):
        assert fmt_duration(30) == "30s"
        assert fmt_duration(90) == "1m30s"
        assert fmt_duration(3660) == "1h01m"
        assert fmt_duration(2 * 86400 + 3 * 3600) == "2d03h"
        assert fmt_duration(None) == "-"
