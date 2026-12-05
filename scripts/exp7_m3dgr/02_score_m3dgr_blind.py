"""Exp-7 Step 2: Independent optical motion-capture scoring of sealed frozen
PG-WIF + FP-Guard cross-platform predictions across all 5 M3DGR sequences.

Scoring protocol uses fixed non-overlapping 5-second longitudinal mocap windows:
  - Uses pre-existing Wheel-float01 heading offset (score_calibration.json,
    -3.060668 rad, zero fitting on test sequences).
  - Non-overlapping fixed 5-second longitudinal displacement windows on a
    sequence-wide grid independent of prediction errors.
  - Reports per-sequence metrics (never pooling adjacent windows as independent
    trials): all 5s windows MAE / P95 / Max, low-turn (|wz|<=0.10 rad/s),
    stationary wheel-float windows (mocap excursion <= 20 mm, wheel >= 100 mm),
    wheel-accurate windows (|wheel err| <= 50 mm), and wheel-slip windows
    (|wheel err| > 100 mm), alongside exact FP-Guard active/fallback fractions
    and reason-bit counts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import argparse
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "exp7_m3dgr"
PRED_DIR = OUT_DIR / "sealed_predictions"
SCORE_CAL_PATH = REPO / "results" / "exp7_m3dgr" / "m3dgr_heading_calibration.json"
MOCAP_DIR = Path("m3dgr_mocap")  # override via --mocap-dir <path>
MAX_MOCAP_GAP_S = 0.10
SEQ_NAMES = ("Wheel-float01", "Wheel-float02", "Sha-turn01", "Sha-turn02", "Varying-illu02")
MOCAP_PATHS: dict[str, Path] = {n: MOCAP_DIR / f"{n}.txt" for n in SEQ_NAMES}

MODELS = [
    "Wheel_Only",
    "PG_WIF_FP_Guard",
    "PG_WIF_FP_Guard_Strict",
    "PG_WIF_Ungated",
    "OE_WIF_FP_Guard",
    "OE_WIF_Ungated",
    "ESKF_ZUPT_NoTilt",
    "FDI_Bridge_NoTilt",
    "CF_DZ_NoTilt",
]


def load_mocap(path: Path):
    rows = np.loadtxt(path)
    t = rows[:, 0]
    xy = rows[:, 1:3]
    yaw = np.unwrap(Rotation.from_quat(rows[:, 4:8]).as_euler("xyz")[:, 2])
    duration = np.diff(t)
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    bad = (duration > MAX_MOCAP_GAP_S) | (distance > 0.05 + 2.0 * duration)
    cuts = np.flatnonzero(bad) + 1
    blocks = [(int(a), int(b)) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)]) if b - a >= 2]
    return t, xy, yaw, blocks


def score_sequence(name: str, heading_offset_rad: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t, xy, yaw, blocks = load_mocap(MOCAP_PATHS[name])
    d = np.load(PRED_DIR / f"{name}.frozen_preds.npz", allow_pickle=False)
    pred_t = np.asarray(d["t_unix_s"], dtype=np.float64)

    # Ensure strictly increasing finite prediction timestamps (skip any duplicate wheel poll in interpolation)
    uniq_mask = np.r_[True, np.diff(pred_t) > 1e-9] & np.isfinite(pred_t)
    pred_t_u = pred_t[uniq_mask]
    methods = {mk: np.asarray(d[f"y_{mk}"], dtype=np.float64)[uniq_mask] for mk in MODELS}

    finite = np.isfinite(pred_t_u) & np.logical_and.reduce([np.isfinite(x) for x in methods.values()])
    cuts = np.flatnonzero((np.diff(pred_t_u) > 0.35) | ~finite[1:] | ~finite[:-1]) + 1
    pred_blocks = [
        (float(pred_t_u[a]), float(pred_t_u[b - 1]))
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(pred_t_u)])
        if b - a >= 2 and finite[a]
    ]
    start = float(pred_t_u[0])

    rows_5s: list[dict[str, Any]] = []
    rows_cont: list[dict[str, Any]] = []

    for ai, bi in blocks:
        ts, pos, ang = t[ai:bi], xy[ai:bi], yaw[ai:bi]
        mid = 0.5 * (ang[1:] + ang[:-1]) + heading_offset_rad
        ds = np.sum(np.column_stack([np.cos(mid), np.sin(mid)]) * np.diff(pos, axis=0), axis=1)
        ref_mm = np.r_[0.0, np.cumsum(ds) * 1000.0]

        for ps, pe in pred_blocks:
            left, right = max(ps, float(ts[0])), min(pe, float(ts[-1]))
            if right - left < 1.0:
                continue

            def measure(begin: float, end: float, kind: str) -> dict[str, Any]:
                grid = np.linspace(begin, end, max(2, round((end - begin) * 20) + 1))
                ref = np.interp(grid, ts, ref_mm)
                ref = ref - ref[0]
                ia, ib = np.searchsorted(ts, [begin, end])
                p0 = np.array([np.interp(begin, ts, col) for col in pos.T])
                p1 = np.array([np.interp(end, ts, col) for col in pos.T])
                pts = np.vstack([p0, pos[ia:ib], p1])
                excursion = float(np.max(np.linalg.norm(pts - p0, axis=1)) * 1000.0)
                yaw_path = float(np.sum(np.abs(np.diff(np.interp(grid, ts, ang)))))
                dur = end - begin
                row: dict[str, Any] = {
                    "sequence": name,
                    "kind": kind,
                    "start_rel_s": begin - start,
                    "duration_s": dur,
                    "ref_delta_mm": float(ref[-1]),
                    "max_planar_excursion_mm": excursion,
                    "mean_abs_yaw_rate_rad_s": yaw_path / dur,
                }
                for mk, arr in methods.items():
                    v = np.interp(grid, pred_t_u, arr)
                    v = v - v[0]
                    err = v - ref
                    row[f"{mk}_delta_mm"] = float(v[-1])
                    row[f"{mk}_err_mm"] = float(err[-1])
                    row[f"{mk}_abs_err_mm"] = float(abs(err[-1]))
                return row

            rows_cont.append(measure(left, right, "continuous"))
            step = 5.0
            first = int(np.ceil((left - start) / step - 1e-8))
            last = int(np.floor((right - start) / step + 1e-8))
            for k in range(first, last):
                rows_5s.append(measure(start + k * step, start + (k + 1) * step, "5s"))

    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_windows": 0}
        out: dict[str, Any] = {"n_windows": len(sub)}
        w_abs = np.array([r["Wheel_Only_abs_err_mm"] for r in sub], dtype=float)
        for mk in MODELS:
            ea = np.array([r[f"{mk}_abs_err_mm"] for r in sub], dtype=float)
            rec = {
                "mae_mm": float(np.mean(ea)),
                "median_mm": float(np.median(ea)),
                "p95_mm": float(np.percentile(ea, 95)),
                "max_mm": float(np.max(ea)),
            }
            if mk != "Wheel_Only":
                diff = w_abs - ea
                rec["better_gt_1mm"] = int(np.sum(diff > 1.0))
                rec["within_1mm"] = int(np.sum(np.abs(diff) <= 1.0))
                rec["worse_gt_1mm"] = int(np.sum(diff < -1.0))
            out[mk] = rec
        return out

    longest_cont = max(rows_cont, key=lambda r: r["duration_s"]) if rows_cont else None
    summary = {
        "sequence": name,
        "mocap_breaks": len(blocks) - 1,
        "longest_continuous_s": float(longest_cont["duration_s"]) if longest_cont else 0.0,
        "longest_continuous_signed_err_mm": (
            {mk: float(longest_cont[f"{mk}_err_mm"]) for mk in MODELS} if longest_cont else {}
        ),
        "all_5s": agg(rows_5s),
        "low_turn_5s": agg([r for r in rows_5s if r["mean_abs_yaw_rate_rad_s"] <= 0.10]),
        "high_turn_5s": agg([r for r in rows_5s if r["mean_abs_yaw_rate_rad_s"] > 0.10]),
        "wheel_accurate_5s_le50mm": agg([r for r in rows_5s if r["Wheel_Only_abs_err_mm"] <= 50.0]),
        "wheel_slip_5s_gt100mm": agg([r for r in rows_5s if r["Wheel_Only_abs_err_mm"] > 100.0]),
        "wheel_float_5s_excur20_wheel100": agg([
            r for r in rows_5s
            if r["max_planar_excursion_mm"] <= 20.0 and abs(r["Wheel_Only_delta_mm"]) >= 100.0
        ]),
    }
    return rows_5s, summary


def main() -> None:
    global OUT_DIR, PRED_DIR, SCORE_CAL_PATH, MOCAP_DIR, MOCAP_PATHS
    ap = argparse.ArgumentParser(description="Exp-7 blind mocap 5-second longitudinal scoring")
    ap.add_argument("--mocap-dir", type=Path, default=MOCAP_DIR, help="Directory holding official M3DGR <Seq>.txt files")
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR, help="Directory holding sealed <Seq>.frozen_preds.npz files")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for scoring summaries")
    ap.add_argument("--score-cal", type=Path, default=SCORE_CAL_PATH, help="Heading calibration JSON")
    args = ap.parse_args()
    MOCAP_DIR, PRED_DIR, OUT_DIR, SCORE_CAL_PATH = args.mocap_dir, args.pred_dir, args.out_dir, args.score_cal
    MOCAP_PATHS = {n: MOCAP_DIR / f"{n}.txt" for n in SEQ_NAMES}
    cal = json.loads(SCORE_CAL_PATH.read_text(encoding="utf-8"))
    heading_rad = float(cal["heading_offset_rad"])
    manifest = json.loads((OUT_DIR / "sealed_replay_manifest.json").read_text(encoding="utf-8"))

    all_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "heading_offset_rad": heading_rad,
        "heading_offset_source": str(SCORE_CAL_PATH),
        "sequences": {},
    }

    print(f"{'Sequence':15s} | {'n5s':3s} | {'Wheel':8s} | {'PG+Guard':8s} | {'Act%':5s} | {'PG(noG)':8s} | {'OE(noG)':8s} | {'ESKF':8s} | {'FDI':8s} | {'CF-DZ':8s}")
    print("-" * 114)
    for name in MOCAP_PATHS:
        rows_5s, summ = score_sequence(name, heading_rad)
        all_rows.extend(rows_5s)
        g = manifest["sequences"][name]["guard_diagnostics"]["PG_WIF_FP_Guard"]
        g_st = manifest["sequences"][name]["guard_diagnostics"]["PG_WIF_FP_Guard_Strict"]
        summ["fp_guard_active_fraction"] = g["active_fraction"]
        summ["fp_guard_fallback_fraction"] = g["fallback_to_wheel_fraction"]
        summ["fp_guard_reason_counts"] = g["reason_bit_counts"]
        summ["fp_guard_strict_reason_counts"] = g_st["reason_bit_counts"]
        report["sequences"][name] = summ

        a5 = summ["all_5s"]
        print(
            f"{name:15s} | {a5['n_windows']:3d} | "
            f"{a5['Wheel_Only']['mae_mm']:8.2f} | "
            f"{a5['PG_WIF_FP_Guard']['mae_mm']:8.2f} | "
            f"{g['active_fraction']*100:5.1f} | "
            f"{a5['PG_WIF_Ungated']['mae_mm']:8.2f} | "
            f"{a5['OE_WIF_Ungated']['mae_mm']:8.2f} | "
            f"{a5['ESKF_ZUPT_NoTilt']['mae_mm']:8.2f} | "
            f"{a5['FDI_Bridge_NoTilt']['mae_mm']:8.2f} | "
            f"{a5['CF_DZ_NoTilt']['mae_mm']:8.2f}"
        )

    print("\n--- High-Slip Windows (|Wheel err| > 100 mm) ---")
    for name in MOCAP_PATHS:
        sub = report["sequences"][name]["wheel_slip_5s_gt100mm"]
        if sub["n_windows"] == 0:
            print(f"{name:15s}: n=0")
            continue
        print(
            f"{name:15s} (n={sub['n_windows']:2d}): Wheel={sub['Wheel_Only']['mae_mm']:7.2f} | "
            f"PG+Guard={sub['PG_WIF_FP_Guard']['mae_mm']:7.2f} | "
            f"PG(noG)={sub['PG_WIF_Ungated']['mae_mm']:7.2f} (better={sub['PG_WIF_Ungated']['better_gt_1mm']}/{sub['n_windows']}) | "
            f"OE(noG)={sub['OE_WIF_Ungated']['mae_mm']:7.2f} | "
            f"ESKF={sub['ESKF_ZUPT_NoTilt']['mae_mm']:7.2f} | FDI={sub['FDI_Bridge_NoTilt']['mae_mm']:7.2f}"
        )

    print("\n--- Wheel-Accurate Windows (|Wheel err| <= 50 mm) ---")
    for name in MOCAP_PATHS:
        sub = report["sequences"][name]["wheel_accurate_5s_le50mm"]
        if sub["n_windows"] == 0:
            continue
        print(
            f"{name:15s} (n={sub['n_windows']:2d}): Wheel={sub['Wheel_Only']['mae_mm']:6.2f} | "
            f"PG+Guard={sub['PG_WIF_FP_Guard']['mae_mm']:6.2f} | "
            f"PG(noG)={sub['PG_WIF_Ungated']['mae_mm']:6.2f} | "
            f"OE(noG)={sub['OE_WIF_Ungated']['mae_mm']:6.2f} | "
            f"ESKF={sub['ESKF_ZUPT_NoTilt']['mae_mm']:6.2f} | FDI={sub['FDI_Bridge_NoTilt']['mae_mm']:6.2f}"
        )

    print("\n--- Pure Stationary Wheel-Float Windows (Mocap excursion <= 20 mm, |Wheel| >= 100 mm) ---")
    for name in MOCAP_PATHS:
        sub = report["sequences"][name]["wheel_float_5s_excur20_wheel100"]
        if sub["n_windows"] == 0:
            continue
        print(
            f"{name:15s} (n={sub['n_windows']:2d}): Wheel={sub['Wheel_Only']['mae_mm']:7.2f} | "
            f"PG+Guard={sub['PG_WIF_FP_Guard']['mae_mm']:7.2f} | "
            f"PG(noG)={sub['PG_WIF_Ungated']['mae_mm']:7.2f} | "
            f"OE(noG)={sub['OE_WIF_Ungated']['mae_mm']:7.2f} | "
            f"ESKF={sub['ESKF_ZUPT_NoTilt']['mae_mm']:7.2f} | FDI={sub['FDI_Bridge_NoTilt']['mae_mm']:7.2f}"
        )

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "exp7_m3dgr_windows_5s.csv", index=False)
    (OUT_DIR / "exp7_m3dgr_score_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Exp-7 scoring report to {OUT_DIR}")


if __name__ == "__main__":
    main()
