"""
Validate a tools/dump_frames.py CSV, and optionally compare it to a reference.

    python tools/compare_frames.py outputs/baseline_frames.csv
    python tools/compare_frames.py outputs/baseline_frames.csv outputs/postfix_frames.csv

Exit code 0 = valid (and, if two files are given, every analysis column is
identical within --tol); 1 otherwise. Timing columns are ignored.
"""
from __future__ import annotations

import argparse
import csv
import sys

TIMING_COLUMNS = {"process_ms", "track_ms", "flow_ms"}
CATEGORICAL = {"raw_worst_zone", "raw_worst_state", "smoothed_worst_zone", "smoothed_worst_band",
               "alert_level", "alert_reason",
               # Step 2 tracking diagnostics (may be empty = not measurable); compared as text.
               "detections", "untracked", "track_ids"}
MAY_BE_EMPTY = {"alert_reason", "detections", "untracked", "track_ids"}
STATES = {"Normal", "Moderate", "Dense", "Risky"}
LEVELS = {"NORMAL", "MODERATE", "HIGH RISK", "CRITICAL"}
ZONES = {f"{r}-{c}" for r in range(3) for c in range(3)}


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(path, rows):
    problems = []
    if not rows:
        return [f"{path}: no rows"]
    required = ["frame_index", "video_time_s", "dt_s", "people", "raw_worst_cri", "smoothed_worst_cri",
                "raw_worst_state", "alert_level"]
    missing = [c for c in required if c not in rows[0]]
    if missing:
        return [f"missing columns: {missing}"]
    prev_t = None
    for i, r in enumerate(rows):
        where = f"row {i}"
        empty = [k for k, v in r.items() if v is None or (v == "" and k not in MAY_BE_EMPTY)]
        if empty:
            problems.append(f"{where}: empty values in {empty}")
        if int(r["frame_index"]) != i:
            problems.append(f"{where}: frame_index {r['frame_index']} != {i}")
        t, dt = float(r["video_time_s"]), float(r["dt_s"])
        if dt <= 0:
            problems.append(f"{where}: dt_s {dt} <= 0")
        if prev_t is not None and abs((t - prev_t) - dt) > 1e-9:
            problems.append(f"{where}: timestamp step {t - prev_t} != dt {dt}")
        prev_t = t
        if int(r["people"]) < 0:
            problems.append(f"{where}: negative people")
        for prefix, score_col in (("raw_", "raw_worst_cri"), ("sm_", "smoothed_worst_cri")):
            score = float(r[score_col])
            if not 0.0 <= score <= 1.0:
                problems.append(f"{where}: {score_col} {score} outside [0, 1]")
            parts = [float(r[prefix + k]) for k in ("density", "flow", "speed", "gradient")]
            if any(p < 0 for p in parts):
                problems.append(f"{where}: negative {prefix} contribution")
            if abs(sum(parts) - score) > 1e-9:
                problems.append(f"{where}: {prefix} contributions sum {sum(parts)} != {score_col} {score}")
        for k in [k for k in r if k.startswith("raw_cri_z")]:
            if not 0.0 <= float(r[k]) <= 1.0:
                problems.append(f"{where}: {k} outside [0, 1]")
        zone_cri = max(float(r[k]) for k in r if k.startswith("raw_cri_z"))
        if abs(zone_cri - float(r["raw_worst_cri"])) > 1e-12:
            problems.append(f"{where}: raw_worst_cri is not the max zone CRI")
        if r["raw_worst_state"] not in STATES or r["smoothed_worst_band"] not in STATES:
            problems.append(f"{where}: invalid state")
        if r["alert_level"] not in LEVELS:
            problems.append(f"{where}: invalid alert_level {r['alert_level']!r}")
        if r["raw_worst_zone"] not in ZONES or r["smoothed_worst_zone"] not in ZONES:
            problems.append(f"{where}: invalid zone id")
        if r["alert_level"] != "NORMAL" and not r["alert_reason"]:
            problems.append(f"{where}: non-NORMAL alert without a reason")
        if "track_ids" in r:
            ids = r["track_ids"].split()
            if len(ids) != int(r["people"]) or len(set(ids)) != len(ids):
                problems.append(f"{where}: track_ids ({len(ids)}, unique {len(set(ids))}) != people {r['people']}")
        if r.get("detections"):
            det, unt = int(r["detections"]), int(r["untracked"])
            if unt < 0 or det != int(r["people"]) + unt:
                problems.append(f"{where}: detections {det} != people {r['people']} + untracked {unt}")
    return problems


def compare(a_rows, b_rows, tol):
    diffs = []
    if len(a_rows) != len(b_rows):
        diffs.append(f"row count differs: {len(a_rows)} vs {len(b_rows)}")
    cols = [c for c in a_rows[0] if c not in TIMING_COLUMNS]
    missing = sorted(set(a_rows[0]) - set(b_rows[0]))
    if missing:
        diffs.append(f"columns missing from candidate: {missing}")
    only_b = sorted(set(b_rows[0]) - set(a_rows[0]))
    if only_b:
        print(f"  note: columns only in candidate (not compared): {only_b}")
    summary = {}
    for c in cols:
        if c not in b_rows[0]:
            continue
        if c in CATEGORICAL:
            n = sum(1 for a, b in zip(a_rows, b_rows) if a[c] != b[c])
            summary[c] = f"{n} mismatching rows"
            if n:
                diffs.append(f"{c}: {n} mismatching rows")
        else:
            d = [abs(float(a[c]) - float(b[c])) for a, b in zip(a_rows, b_rows)]
            mx, mean = max(d), sum(d) / len(d)
            summary[c] = f"max |diff| {mx:.3g}, mean {mean:.3g}"
            if mx > tol:
                diffs.append(f"{c}: max |diff| {mx:.6g} > tol {tol}")
    return diffs, summary


def describe(rows):
    n = len(rows)
    people = [int(r["people"]) for r in rows]
    from collections import Counter
    print(f"  rows={n} frames {rows[0]['frame_index']}..{rows[-1]['frame_index']} "
          f"video_time {float(rows[0]['video_time_s']):.3f}..{float(rows[-1]['video_time_s']):.3f} s")
    print(f"  people: mean {sum(people) / n:.2f}, min {min(people)}, max {max(people)}, zero-frames {people.count(0)}")
    for col in ("raw_worst_cri", "smoothed_worst_cri"):
        v = [float(r[col]) for r in rows]
        print(f"  {col}: mean {sum(v) / n:.4f}, min {min(v):.4f}, max {max(v):.4f}")
    print(f"  raw_worst_state counts: {dict(Counter(r['raw_worst_state'] for r in rows))}")
    print(f"  smoothed_worst_band counts: {dict(Counter(r['smoothed_worst_band'] for r in rows))}")
    print(f"  alert_level counts: {dict(Counter(r['alert_level'] for r in rows))}")
    if "track_ids" in rows[0]:
        ids = set()
        for r in rows:
            ids.update(r["track_ids"].split())
        print(f"  unique track IDs: {len(ids)}")
    if rows[0].get("untracked", "") != "":
        unt = [int(r["untracked"]) for r in rows]
        det = [int(r["detections"]) for r in rows]
        print(f"  detections/frame: mean {sum(det) / n:.2f}, max {max(det)}")
        print(f"  untracked/frame: mean {sum(unt) / n:.2f}, max {max(unt)}, total {sum(unt)}, "
              f"frames with any {sum(1 for u in unt if u)}")
    if "process_ms" in rows[0]:
        print(f"  mean process_ms {sum(float(r['process_ms']) for r in rows) / n:.1f}, "
              f"track_ms {sum(float(r['track_ms']) for r in rows) / n:.1f}, "
              f"flow_ms {sum(float(r['flow_ms']) for r in rows) / n:.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("candidate", nargs="?")
    p.add_argument("--tol", type=float, default=0.0, help="Max allowed |diff| for numeric columns (default 0 = exact).")
    args = p.parse_args()

    ok = True
    for path in [args.reference] + ([args.candidate] if args.candidate else []):
        rows = load(path)
        problems = validate(path, rows)
        print(f"VALIDATE {path}: {'OK' if not problems else f'{len(problems)} PROBLEM(S)'}")
        for pr in problems[:20]:
            print("  -", pr)
        describe(rows)
        ok &= not problems
    if args.candidate:
        diffs, summary = compare(load(args.reference), load(args.candidate), args.tol)
        print(f"COMPARE {args.reference} vs {args.candidate} (timing columns ignored, tol={args.tol}):")
        for c, s in summary.items():
            print(f"  {c:22s} {s}")
        print("RESULT:", "IDENTICAL" if not diffs else "DIFFERENT")
        for d in diffs:
            print("  -", d)
        ok &= not diffs
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
