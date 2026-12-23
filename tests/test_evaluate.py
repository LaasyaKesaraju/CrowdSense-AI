"""
Self-checks for the benchmark harness (src/evaluate.py). Pure maths and
label parsing only -- no model, video or dataset needed.

    python tests/test_evaluate.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import evaluate as ev  # noqa: E402


def test_auc_known_cases():
    assert abs(ev.roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) - 1.0) < 1e-12
    assert abs(ev.roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) - 0.0) < 1e-12
    assert abs(ev.roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) - 0.5) < 1e-12
    # 3 positives x 2 negatives = 6 pairs; positive wins 5, ties 0 -> 5/6
    assert abs(ev.roc_auc([0.9, 0.7, 0.3, 0.5, 0.1], [1, 1, 1, 0, 0]) - 5 / 6) < 1e-12
    print("test_auc_known_cases: PASS")


def test_eer_and_single_class():
    assert ev.eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 0.0
    assert np.isnan(ev.roc_auc([0.1, 0.2], [1, 1]))
    print("test_eer_and_single_class: PASS")


def test_count_metrics():
    m = ev.count_metrics([10, 12, 8], [11, 11, 11])
    assert abs(m["MAE"] - 5 / 3) < 1e-12
    assert abs(m["RMSE"] - np.sqrt((1 + 1 + 9) / 3)) < 1e-12
    assert abs(m["mean_bias"] + 1.0) < 1e-12
    print("test_count_metrics: PASS")


def test_ucsd_gt_parser():
    text = ("TestVideoFile{end+1}.gt_frame = [61:180];\n"
            "TestVideoFile{end+1}.gt_frame = [5:90, 140:200];\n")
    assert ev.parse_ucsd_gt(text) == [[(60, 179)], [(4, 89), (139, 199)]]
    print("test_ucsd_gt_parser: PASS")


def test_intervals_and_delay():
    assert ev.parse_intervals("485-620, 900-1000") == [(485, 620), (900, 1000)]
    y = ev.intervals_to_labels([(1, 4)], 6)
    assert list(y) == [0, 1, 1, 1, 1, 0]
    d = ev.detection_delays([0, 0, 0.1, 0.5, 0.6, 0], y, fps=10, threshold=0.3)
    assert d == [{"onset_frame": 1, "end_frame": 4, "detected": True, "delay_s": 0.2}]
    print("test_intervals_and_delay: PASS")


if __name__ == "__main__":
    test_auc_known_cases()
    test_eer_and_single_class()
    test_count_metrics()
    test_ucsd_gt_parser()
    test_intervals_and_delay()
    print("\nAll evaluation-harness tests passed.")
