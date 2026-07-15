import math

import pytest

from gpusage.core.metrics import HOUR, MetricAccum, cap_dt, hour_of, split_by_hour


class TestCapDt:
    def test_normal_gap_passes_through(self):
        assert cap_dt(5.0, 5.0) == 5.0

    def test_long_gap_capped_at_factor(self):
        assert cap_dt(600.0, 5.0, gap_factor=2.0) == 10.0

    def test_negative_gap_clamped_to_zero(self):
        assert cap_dt(-3.0, 5.0) == 0.0


class TestSplitByHour:
    def test_within_one_hour(self):
        segs = list(split_by_hour(100.0, 105.0))
        assert segs == [(0, 100.0, 105.0)]

    def test_crossing_boundary_is_exact(self):
        t0, t1 = HOUR - 2.0, HOUR + 3.0
        segs = list(split_by_hour(t0, t1))
        assert [b for b, *_ in segs] == [0, int(HOUR)]
        total = sum(e - s for _, s, e in segs)
        assert math.isclose(total, t1 - t0)

    def test_multi_hour_span_additive(self):
        t0, t1 = 10.0, 3 * HOUR + 50.0
        segs = list(split_by_hour(t0, t1))
        assert math.isclose(sum(e - s for _, s, e in segs), t1 - t0)
        # segments are contiguous
        for (_, _, e_prev), (_, s_next, _) in zip(segs, segs[1:]):
            assert e_prev == s_next

    def test_empty_and_inverted_ranges(self):
        assert list(split_by_hour(50.0, 50.0)) == []
        assert list(split_by_hour(60.0, 50.0)) == []

    def test_hour_of_floor(self):
        assert hour_of(HOUR + 1) == int(HOUR)
        assert hour_of(HOUR - 0.5) == 0


class TestMetricAccum:
    def test_basic_integration(self):
        a = MetricAccum()
        a.add_segment(5.0, sm_util_pct=50.0, mem_used_mib=1024.0, job_id="j1")
        a.add_segment(5.0, sm_util_pct=100.0, mem_used_mib=2048.0, job_id="j1")
        assert a.residency_s == 10.0
        assert math.isclose(a.utilized_s, 0.5 * 5 + 1.0 * 5)
        assert math.isclose(a.gb_s, 1.0 * 5 + 2.0 * 5)
        assert math.isclose(a.avg_util_pct, 75.0)
        assert math.isclose(a.avg_mem_mib, 1536.0)
        assert a.peak_util_pct == 100.0
        assert a.peak_mem_mib == 2048.0
        assert a.samples == 2
        assert a.jobs_seen == {"j1"}

    def test_unknown_util_counts_residency_not_utilization(self):
        a = MetricAccum()
        a.add_segment(5.0, sm_util_pct=None, mem_used_mib=1024.0)
        assert a.residency_s == 5.0
        assert a.utilized_s == 0.0
        assert a.avg_util_pct is None
        assert a.efficiency is None
        assert math.isclose(a.gb_s, 5.0)

    def test_efficiency_over_known_time_only(self):
        a = MetricAccum()
        a.add_segment(5.0, sm_util_pct=80.0, mem_used_mib=0.0)
        a.add_segment(5.0, sm_util_pct=None, mem_used_mib=0.0)
        assert math.isclose(a.efficiency, 0.8)

    def test_merge_equals_sequential(self):
        a, b, both = MetricAccum(), MetricAccum(), MetricAccum()
        for acc, util, mem in ((a, 10.0, 100.0), (b, 90.0, 900.0)):
            acc.add_segment(5.0, util, mem, job_id=f"j{util}")
        for util, mem in ((10.0, 100.0), (90.0, 900.0)):
            both.add_segment(5.0, util, mem, job_id=f"j{util}")
        a.merge(b)
        assert math.isclose(a.utilized_s, both.utilized_s)
        assert math.isclose(a.avg_util_pct, both.avg_util_pct)
        assert a.peak_mem_mib == both.peak_mem_mib
        assert a.jobs_seen == both.jobs_seen

    def test_negative_dt_rejected(self):
        with pytest.raises(ValueError):
            MetricAccum().add_segment(-1.0, 0.0, 0.0)
