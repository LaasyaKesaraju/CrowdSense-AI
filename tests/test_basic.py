"""
Basic sanity tests - no video/model download needed. Validates the CRI
math and density grid logic in isolation, which is what to run first
to confirm the environment is set up correctly.
"""

import os
import sys

# tests/ is a sibling of src/, so add src/ to sys.path to import the
# project's packages the same way pipeline.py does.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from risk.cri import CRIEngine, RiskState
from risk.alerts import AlertEngine
from density.density import GridDensityEstimator


def test_cri_states():
    engine = CRIEngine()
    assert engine.compute(0.0, 0.0, 0.0, 0.0).state == RiskState.NORMAL
    assert engine.compute(1.0, 1.0, 1.0, 1.0).state == RiskState.RISKY
    mid = engine.compute(0.5, 0.5, 0.5, 0.5)
    assert mid.state in (RiskState.MODERATE, RiskState.DENSE)
    print("test_cri_states: PASS")


def test_cri_explain_sums_to_score():
    engine = CRIEngine()
    b = engine.compute(0.8, 0.6, 0.4, 0.2)
    total = b.density_contrib + b.flow_conflict_contrib + b.speed_contrib + b.gradient_contrib
    assert abs(total - b.score) < 1e-9
    print("test_cri_explain_sums_to_score: PASS")


def test_density_grid_counts():
    est = GridDensityEstimator(frame_width=300, frame_height=300, rows=3, cols=3)
    # 3 points in top-left cell, 1 in center cell
    centers = [(10, 10), (20, 20), (30, 30), (150, 150)]
    zones = est.estimate(centers)
    zone_map = {z.zone_id: z.count for z in zones}
    assert zone_map[(0, 0)] == 3
    assert zone_map[(1, 1)] == 1
    assert sum(zone_map.values()) == 4
    print("test_density_grid_counts: PASS")


def test_occlusion_fallback_trigger():
    est = GridDensityEstimator(300, 300)
    sparse = [(i, i) for i in range(10)]
    dense = [(i, i) for i in range(50)]
    assert est.should_use_density_map_fallback(sparse) is False
    assert est.should_use_density_map_fallback(dense) is True
    print("test_occlusion_fallback_trigger: PASS")


def test_alert_engine_levels_and_reasons():
    cri = CRIEngine()
    alerts = AlertEngine()

    normal = alerts.build(cri.compute(0.05, 0.05, 0.05, 0.05))
    assert normal.level == "NORMAL"
    assert normal.reason == ""

    # Density-dominant high-risk case: density and flow high, others low.
    high = alerts.build(cri.compute(1.0, 0.9, 0.2, 0.2))
    assert high.level in ("HIGH RISK", "CRITICAL")
    assert "density" in high.reason.lower()

    critical = alerts.build(cri.compute(1.0, 1.0, 1.0, 1.0))
    assert critical.level == "CRITICAL"
    assert critical.reason  # should always explain non-normal alerts
    print("test_alert_engine_levels_and_reasons: PASS")


def _zone_results(score_terms):
    """[(ZoneDensity, CRIBreakdown)] for one zone with the given raw terms."""
    from density.density import ZoneDensity
    return [(ZoneDensity((0, 0), 5, 100.0), CRIEngine().compute(*score_terms))]


def test_smoother_hysteresis():
    from risk.smoothing import RiskSmoother
    # Tiny tau = ~no EMA lag. Thresholds sit between 0.1 s steps to avoid float-sum edge cases.
    sm = RiskSmoother(tau_s=0.01, up_s=0.15, down_s=0.95)
    high = (1.0, 1.0, 1.0, 1.0)
    low = (0.0, 0.0, 0.0, 0.0)
    # A single spike does not escalate...
    _, _, b = sm.update(_zone_results(high), dt=0.1)
    assert b.state == RiskState.NORMAL
    _, _, b = sm.update(_zone_results(high), dt=0.1)
    assert b.state == RiskState.NORMAL
    # ...but one sustained for up_s does.
    _, _, b = sm.update(_zone_results(high), dt=0.1)
    assert b.state == RiskState.RISKY
    # De-escalation waits until calm has lasted down_s seconds.
    for _ in range(10):
        _, _, b = sm.update(_zone_results(low), dt=0.1)
        assert b.state == RiskState.RISKY
    _, _, b = sm.update(_zone_results(low), dt=0.1)
    assert b.state == RiskState.NORMAL
    print("test_smoother_hysteresis: PASS")


def test_smoother_contribs_sum_to_score():
    from risk.smoothing import RiskSmoother
    sm = RiskSmoother(tau_s=1.0)
    sm.update(_zone_results((0.2, 0.1, 0.0, 0.3)), dt=0.1)
    smoothed, _, _ = sm.update(_zone_results((0.9, 0.8, 0.5, 0.1)), dt=0.1)
    c = smoothed[0][1]
    total = c.density_contrib + c.flow_conflict_contrib + c.speed_contrib + c.gradient_contrib
    assert abs(total - c.score) < 1e-9
    print("test_smoother_contribs_sum_to_score: PASS")


def test_flow_downscaled_matches_full_res_motion():
    import cv2
    import numpy as np
    from tracking.flow import FlowCoherenceEstimator
    rng = np.random.default_rng(0)
    base = (rng.random((240, 640)) * 255).astype("uint8")
    base = cv2.GaussianBlur(base, (0, 0), 3)
    f1 = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    f2 = cv2.cvtColor(np.roll(base, 4, axis=1), cv2.COLOR_GRAY2BGR)  # shift right by 4 px
    est = FlowCoherenceEstimator(max_width=320)
    assert est.compute_flow(f1) is None
    flow = est.compute_flow(f2)
    assert flow.shape == (240, 640, 2)  # resized back to full frame
    mean_dx = float(flow[40:-40, 40:-40, 0].mean())
    assert 3.0 < mean_dx < 5.0, mean_dx  # vectors are in full-resolution pixels
    assert FlowCoherenceEstimator.zone_coherence(flow, 40, 40, 600, 200) > 0.9
    print("test_flow_downscaled_matches_full_res_motion: PASS")


def test_zone_label_below_banner():
    import cv2
    from pipeline import BANNER_H, zone_label_y
    # Top-row label: baseline below the banner, and the glyphs' top edge too
    # (same font/scale/thickness as CrowdSensePipeline.annotate).
    y = zone_label_y(0)
    assert y > BANNER_H
    (_, text_h), _ = cv2.getTextSize("n=8 CRI=74 CF", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    assert y - text_h > BANNER_H, (y, text_h)
    # Lower rows keep their original position (zone top + 20).
    assert zone_label_y(180) == 200
    assert zone_label_y(360) == 380
    print("test_zone_label_below_banner: PASS")


def _resolve_quiet(cfg):
    """resolve_tracker_cfg(cfg) -> (result, captured stderr)."""
    import contextlib
    import io
    from tracking.tracker import resolve_tracker_cfg
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        result = resolve_tracker_cfg(cfg)
    return result, err.getvalue()


def test_tracker_cfg_resolution():
    import tempfile
    from pathlib import Path
    from tracking import tracker as tr

    # Default -> project config, no warning.
    (path, src), err = _resolve_quiet(None)
    assert src == "project" and Path(path) == tr.DEFAULT_TRACKER_CFG and Path(path).is_file()
    assert err == ""
    # Stock ultralytics name passes through unchanged.
    assert _resolve_quiet("bytetrack.yaml")[0] == ("bytetrack.yaml", "stock")
    # Relative path resolves against the project root even from another directory.
    cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            (path, src), _ = _resolve_quiet("configs/crowdsense_bytetrack.yaml")
            assert src == "project" and Path(path) == tr.DEFAULT_TRACKER_CFG.resolve()
            os.chdir(cwd)
    finally:
        os.chdir(cwd)
    # Missing explicit file -> stock fallback with a warning.
    (path, src), err = _resolve_quiet("configs/does_not_exist.yaml")
    assert (path, src) == ("bytetrack.yaml", "fallback") and "WARNING" in err
    # Missing project default -> stock fallback with a warning.
    saved = tr.DEFAULT_TRACKER_CFG
    try:
        tr.DEFAULT_TRACKER_CFG = Path(tempfile.gettempdir()) / "no_such_crowdsense_cfg.yaml"
        (path, src), err = _resolve_quiet(None)
        assert (path, src) == ("bytetrack.yaml", "fallback") and "WARNING" in err
    finally:
        tr.DEFAULT_TRACKER_CFG = saved
    print("test_tracker_cfg_resolution: PASS")


def test_project_tracker_cfg_matches_stock():
    from pathlib import Path
    try:
        import ultralytics
        import yaml
    except ImportError:
        print("test_project_tracker_cfg_matches_stock: SKIP (ultralytics/yaml not installed)")
        return
    from tracking.tracker import DEFAULT_TRACKER_CFG
    stock_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    stock = yaml.safe_load(stock_path.read_text(encoding="utf-8"))
    ours = yaml.safe_load(DEFAULT_TRACKER_CFG.read_text(encoding="utf-8"))
    # The project file documents itself as identical to the installed stock values.
    assert ours == stock, {k: (ours.get(k), stock.get(k)) for k in set(ours) | set(stock) if ours.get(k) != stock.get(k)}
    print("test_project_tracker_cfg_matches_stock: PASS")


def test_untracked_counter_logic():
    from functools import partial
    from types import SimpleNamespace
    from tracking.tracker import PersonTracker

    t = PersonTracker.__new__(PersonTracker)  # no model needed for the counting helpers
    # Raw detection counter: sums boxes over results, None boxes count as 0.
    pred = SimpleNamespace(results=[SimpleNamespace(boxes=[1, 2, 3]), SimpleNamespace(boxes=None)])
    t._count_raw_detections(pred)
    assert t._raw_det_count == 3

    # Order check: valid only if our counter runs BEFORE ultralytics' tracking hook.
    def on_predict_postprocess_end(predictor, persist=False):  # stand-in for the real hook
        pass
    on_predict_postprocess_end.__module__ = "ultralytics.trackers.track"
    hook = partial(on_predict_postprocess_end, persist=True)

    def default_noop(predictor):  # ultralytics' default callback of the same event
        pass

    for cbs, expected in (([default_noop, t._count_raw_detections, hook], True),
                          ([default_noop, hook, t._count_raw_detections], False),
                          ([t._count_raw_detections], False)):
        t.model = SimpleNamespace(callbacks={"on_predict_postprocess_end": cbs})
        assert t._check_counter_order() is expected, (cbs, expected)
    print("test_untracked_counter_logic: PASS")


if __name__ == "__main__":
    test_cri_states()
    test_cri_explain_sums_to_score()
    test_density_grid_counts()
    test_occlusion_fallback_trigger()
    test_alert_engine_levels_and_reasons()
    test_smoother_hysteresis()
    test_smoother_contribs_sum_to_score()
    test_flow_downscaled_matches_full_res_motion()
    test_zone_label_below_banner()
    test_tracker_cfg_resolution()
    test_project_tracker_cfg_matches_stock()
    test_untracked_counter_logic()
    print("\nAll basic tests passed.")
