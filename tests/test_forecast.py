"""
Synthetic tests for src/prediction/forecast.py (no video, no model).

    python tests/test_forecast.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from prediction.forecast import (OUTCOME_PENDING, OUTCOME_SCORED, OUTCOME_UNSCORED, STATUS_INSUFFICIENT,
                                 STATUS_OK, DensityProjector, ProjectionConfig)

FPS = 25.0


def _feed(proj, times, values, zone="z"):
    return [proj.observe(zone, t, v) for t, v in zip(times, values)]


def test_constant_series():
    p = DensityProjector()
    times = [i / FPS for i in range(int(10 * FPS))]
    _feed(p, times, [5] * len(times))
    s = p.stats()["overall"]
    assert s["scored"] > 0
    assert s["mae_persistence"] < 1e-9 and s["mae_trend"] < 1e-9, s
    print("test_constant_series: PASS")


def test_linear_rise_trend_beats_persistence():
    p = DensityProjector()
    times = [i / FPS for i in range(int(10 * FPS))]
    _feed(p, times, [2.0 + 1.0 * t for t in times])  # +1 person per second
    s = p.stats()["overall"]
    assert s["scored"] > 0
    assert s["mae_trend"] < 1e-6, s["mae_trend"]                   # exact line -> exact projection
    assert abs(s["mae_persistence"] - 2.0) < 1e-6, s["mae_persistence"]  # misses slope * H = 2
    assert s["mae_trend"] < s["mae_persistence"]
    print("test_linear_rise_trend_beats_persistence: PASS")


def test_too_few_points():
    p = DensityProjector(ProjectionConfig(min_points=5))
    out = _feed(p, [0.0, 0.5, 1.0, 2.0], [1, 2, 3, 4])  # 4 points, even with span >= W/2
    assert all(o.status == STATUS_INSUFFICIENT for o in out)
    assert all(o.persistence is None and o.trend is None and o.outcome is None for o in out)
    print("test_too_few_points: PASS")


def test_short_span_is_insufficient():
    p = DensityProjector()  # W = 4 -> need span >= 2 s
    out = _feed(p, [i * 0.1 for i in range(15)], [3] * 15)  # 15 points over 1.4 s
    assert all(o.status == STATUS_INSUFFICIENT for o in out)
    print("test_short_span_is_insufficient: PASS")


def test_large_gap_is_insufficient():
    p = DensityProjector()  # max_gap_s = 1
    times = [i * 0.1 for i in range(31)]          # 0.0 .. 3.0 s, enough history
    out = _feed(p, times, [3] * len(times))
    assert out[-1].status == STATUS_OK
    after_gap = p.observe("z", 4.5, 3)            # 1.5 s gap inside the window
    assert after_gap.status == STATUS_INSUFFICIENT and after_gap.trend is None
    # Once the gap has left the 4 s window, projections resume.
    t, last = 4.5, None
    while t < 9.0:
        t = round(t + 0.1, 10)
        last = p.observe("z", t, 3)
    assert last.status == STATUS_OK
    print("test_large_gap_is_insufficient: PASS")


def test_clamping_at_zero():
    p = DensityProjector()
    times = [i / FPS for i in range(int(4 * FPS))]
    out = _feed(p, times, [max(10.0 - 3.0 * t, 0.0) for t in times])
    ok = [o for o in out if o.status == STATUS_OK]
    assert ok, "expected some projections"
    assert all(o.trend >= 0.0 for o in ok)
    assert any(o.trend == 0.0 and o.last_count + o.slope_per_s * 2.0 < 0 for o in ok)  # clamped case occurred
    print("test_clamping_at_zero: PASS")


def test_scored_only_when_target_reached_and_exactly_once():
    p = DensityProjector(ProjectionConfig(score_tolerance_s=0.5))
    times = [i * 0.2 for i in range(16)]            # 0.0 .. 3.0 s
    out = _feed(p, times, [4] * len(times))
    first_ok = next(o for o in out if o.status == STATUS_OK)
    assert first_ok.outcome == OUTCOME_PENDING     # target (created + 2 s) not reached yet
    target = first_ok.target_t
    t = times[-1]
    while t + 0.2 < target - 1e-9:                  # observations before the target: still pending
        t = round(t + 0.2, 10)
        p.observe("z", t, 9)
        assert first_ok.outcome == OUTCOME_PENDING
    p.observe("z", round(t + 0.2, 10), 7)           # first observation at/after the target
    assert first_ok.outcome == OUTCOME_SCORED and first_ok.observed == 7
    snapshot = (first_ok.observed, first_ok.observed_t, dict(first_ok.abs_err))
    for k in range(1, 30):                          # later observations must not rescore it
        p.observe("z", round(t + 0.2 + 0.2 * k, 10), 100)
    assert (first_ok.observed, first_ok.observed_t, first_ok.abs_err) == snapshot
    # Every scored projection was scored by the FIRST observation at/after its target.
    obs_times = sorted({pr.created_t for pr in p.projections})
    for pr in p.projections:
        if pr.outcome == OUTCOME_SCORED:
            first_at_or_after = next(x for x in obs_times if x >= pr.target_t - 1e-9)
            assert pr.observed_t == first_at_or_after
    s = p.stats()["overall"]
    assert s["scored"] + s["unscored"] + s["pending"] + s["insufficient_history"] == s["projections"]
    print("test_scored_only_when_target_reached_and_exactly_once: PASS")


def test_unscored_when_no_observation_within_tolerance():
    p = DensityProjector(ProjectionConfig(score_tolerance_s=0.5))
    times = [i * 0.1 for i in range(31)]            # 0.0 .. 3.0
    out = _feed(p, times, [2] * len(times))
    pending = [o for o in out if o.outcome == OUTCOME_PENDING]
    assert pending
    p.observe("z", 6.0, 2)                          # jump past every target + tolerance
    assert all(o.outcome == OUTCOME_UNSCORED for o in pending)
    print("test_unscored_when_no_observation_within_tolerance: PASS")


def test_no_look_ahead():
    rng = np.random.default_rng(1)
    times = [i / FPS for i in range(200)]
    values = list(rng.integers(0, 12, size=len(times)).astype(float))
    full = DensityProjector()
    out_full = _feed(full, times, values)
    # A projection made at index k must equal one made by a projector that never
    # saw anything after k.
    for k in (60, 120, 199):
        partial = DensityProjector()
        out_part = _feed(partial, times[:k + 1], values[:k + 1])
        a, b = out_full[k], out_part[k]
        assert (a.status, a.persistence, a.trend) == (b.status, b.persistence, b.trend)
    # Time travel is rejected.
    try:
        full.observe("z", times[10], 1)
        raise AssertionError("out-of-order observation was accepted")
    except ValueError:
        pass
    print("test_no_look_ahead: PASS")


def test_irregular_timestamps_and_stride():
    rng = np.random.default_rng(2)
    # Irregular steps 0.03..0.25 s (e.g. a live loop that skips frames).
    times = list(np.cumsum(rng.uniform(0.03, 0.25, size=120)))
    values = [3.0 + 0.5 * t for t in times]
    p = DensityProjector()
    out = _feed(p, times, values)
    ok = [o for o in out if o.status == STATUS_OK]
    assert ok
    # Slope = least squares over the last W seconds, as documented.
    o = ok[-1]
    win = [(t, v) for t, v in zip(times, values) if o.created_t - 4.0 - 1e-9 <= t <= o.created_t]
    ref = np.polyfit([w[0] for w in win], [w[1] for w in win], 1)[0]
    assert abs(o.slope_per_s - ref) < 1e-9 and o.n_points == len(win)
    s = p.stats()["overall"]
    assert s["scored"] > 0 and s["mae_trend"] < s["mae_persistence"]
    # Frame stride 2 at 25 fps: timestamps idx*2/25 behave like any other clock.
    p2 = DensityProjector()
    _feed(p2, [i * 2 / FPS for i in range(150)], [6] * 150)
    s2 = p2.stats()["overall"]
    assert s2["scored"] > 0 and s2["mae_persistence"] < 1e-9
    print("test_irregular_timestamps_and_stride: PASS")


def test_projected_density_and_per_zone_stats():
    p = DensityProjector(ProjectionConfig(zone_capacity=8))
    times = [i / FPS for i in range(int(6 * FPS))]
    for t in times:
        p.observe_frame(t, {(0, 0): 4, (0, 1): 2.0 + 2.0 * t})
    last = [pr for pr in p.projections if pr.zone == (0, 1) and pr.status == STATUS_OK][-1]
    assert last.projected_density("trend") == 1.0          # capped at 1
    assert last.projected_density("persistence") == min(last.last_count / 8, 1.0)
    st = p.stats()
    assert set(st["per_zone"]) == {(0, 0), (0, 1)}
    assert st["per_zone"][(0, 0)]["mae_trend"] < 1e-9
    assert st["overall"]["scored"] == sum(z["scored"] for z in st["per_zone"].values())
    print("test_projected_density_and_per_zone_stats: PASS")


if __name__ == "__main__":
    test_constant_series()
    test_linear_rise_trend_beats_persistence()
    test_too_few_points()
    test_short_span_is_insufficient()
    test_large_gap_is_insufficient()
    test_clamping_at_zero()
    test_scored_only_when_target_reached_and_exactly_once()
    test_unscored_when_no_observation_within_tolerance()
    test_no_look_ahead()
    test_irregular_timestamps_and_stride()
    test_projected_density_and_per_zone_stats()
    print("\nAll forecast tests passed.")
