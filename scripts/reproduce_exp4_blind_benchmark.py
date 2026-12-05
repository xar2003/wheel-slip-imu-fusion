#!/usr/bin/env python3
"""One-command portable reproduction of Exp-4 (Prospective Blind Post-Realignment Benchmark).

Runs strictly on repo-local frozen weights (`weights/`) and compact benchmark data
(`data/exp4_prospective_blind_benchmark/`) with zero PyTorch dependency and zero hardcoded host paths.

Usage:
  python -B scripts/reproduce_exp4_blind_benchmark.py              # Reproduces 7 headline models (~1.5 min)
  python -B scripts/reproduce_exp4_blind_benchmark.py --all-17     # Reproduces ALL 17 frozen models (~4.5 min)
  python -B scripts/reproduce_exp4_blind_benchmark.py --models PG_WIF_FP_Guard,OE_WIF_FP_Guard,Wheel_Only
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wheel_slip_imu.models_frozen import load_frozen_configs, predict_replay_dict
from wheel_slip_imu.nomenclature import ALL_17_MODELS, HEADLINE_7_MODELS, MODEL_DISPLAY_NAMES, resolve_model_key

S_NON_TPL = ("S1", "S2", "S3", "S4", "S5", "S6")
P_NON_TPL = ("P1", "P2", "P3", "P4", "P5")
ALL_FAULTS = ("S0", "P0") + S_NON_TPL + P_NON_TPL


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    value_col: str,
    *,
    n_boot: int = 5000,
    seed: int = 83,
) -> dict[str, float]:
    """Exact 18-round-trip-cluster paired bootstrap (`A - B`, negative favors A)."""
    merged = df_a[["replay_id", "trip_cluster", value_col]].merge(
        df_b[["replay_id", value_col]], on="replay_id", suffixes=("_a", "_b")
    )
    merged["diff"] = merged[f"{value_col}_a"] - merged[f"{value_col}_b"]
    clusters = sorted(merged["trip_cluster"].unique())
    by_cl = [merged.loc[merged["trip_cluster"] == c, "diff"].to_numpy(dtype=np.float64) for c in clusters]
    n_cl = len(by_cl)
    point = float(merged["diff"].mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    cl_sums = np.array([a.sum() for a in by_cl], dtype=np.float64)
    cl_cnts = np.array([len(a) for a in by_cl], dtype=np.float64)
    boot_means = cl_sums[idx].sum(axis=1) / cl_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {"diff_mean_mm": point, "ci95_lo_mm": float(lo), "ci95_hi_mm": float(hi)}


def evaluate_models(models: tuple[str, ...], *, check_tape_scale: bool = True, out_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    models = tuple(resolve_model_key(m) for m in models)
    configs = load_frozen_configs(REPO_ROOT / "weights")
    blind_dir = REPO_ROOT / "data" / "exp4_prospective_blind_benchmark" / "blind_inputs"
    gt_dir = REPO_ROOT / "data" / "exp4_prospective_blind_benchmark" / "ground_truth"

    idx = json.loads((blind_dir / "index.json").read_text(encoding="utf-8"))
    bmap = json.loads((gt_dir / "blind_id_map.json").read_text(encoding="utf-8"))
    anchors = json.loads((gt_dir / "leg_scoring_anchors.json").read_text(encoding="utf-8"))["legs"]
    sens_cfg = json.loads((gt_dir / "sensitivity_scale_preregistered.json").read_text(encoding="utf-8"))
    sens_mult = float(sens_cfg["sensitivity_multiplier_vs_b1"])

    print(f"Loading 511 blind replays from {blind_dir} ...", flush=True)
    replays: dict[str, dict[str, Any]] = {}
    for entry in idx["replays"]:
        rid = entry["replay_id"]
        with np.load(blind_dir / entry["file"], allow_pickle=False) as z:
            replays[rid] = {k: z[k] for k in z.files}

    preds: dict[str, dict[str, dict[str, Any]]] = {}
    for m in models:
        tm = time.time()
        preds[m] = {}
        for rid, z in replays.items():
            preds[m][rid] = predict_replay_dict(m, z, configs)
        print(f"  [{MODEL_DISPLAY_NAMES[m]:28s}] 511 replays done in {time.time() - tm:.2f}s", flush=True)

    formal_rows = []
    two_stage_rows = []
    for rid, meta in bmap["replays"].items():
        if not meta["in_primary_denominator"]:
            continue
        anc = anchors[meta["blind_leg_id"]]
        kp = int(anc["park_index"])
        L_park = float(anc["park_laser_mm"])
        w_arr = replays[rid]["w"]
        h_rid = meta["healthy_replay_id"]
        for m in models:
            y_arr = preds[m][rid]["y"]
            y_park = float(y_arr[kp])
            w_park = float(w_arr[kp])
            fc_park = abs(w_park - y_park)
            fc_full_max = float(np.max(np.abs(w_arr - y_arr)))
            err_laser = abs(y_park - L_park)
            if meta["is_formal"]:
                y_h_park = float(preds[m][h_rid]["y"][kp])
                err_R = abs(y_park - y_h_park) if meta["fault_code"] != "H" else 0.0
                formal_rows.append(dict(
                    replay_id=rid,
                    slot=meta["slot"],
                    trip_cluster=meta["trip_cluster"],
                    speed_rpm=float(meta["speed_rpm"]),
                    distance_mm=float(meta["distance_mm"]),
                    fault_code=meta["fault_code"],
                    model_key=m,
                    err_laser_mm=err_laser,
                    false_comp_park_mm=fc_park,
                    false_comp_full_max_mm=fc_full_max,
                    err_R_mm=err_R,
                ))
            elif meta["is_special"]:
                two_stage_rows.append(dict(
                    replay_id=rid,
                    slot=meta["slot"],
                    model_key=m,
                    err_laser_mm=err_laser,
                    false_comp_full_max_mm=fc_full_max,
                ))

    df_f = pd.DataFrame(formal_rows)
    df_s = pd.DataFrame(two_stage_rows)

    ref_df = pd.read_csv(REPO_ROOT / "results" / "exp4_main_summary_table.csv").set_index("model_key")
    summary_rows = []
    max_table_diff = 0.0
    for m in models:
        sub = df_f[df_f["model_key"] == m]
        sub_h = sub[sub["fault_code"] == "H"]
        sub_s0 = sub[sub["fault_code"] == "S0"]
        sub_p0 = sub[sub["fault_code"] == "P0"]
        sub_s = sub[sub["fault_code"].isin(S_NON_TPL)]
        sub_p = sub[sub["fault_code"].isin(P_NON_TPL)]
        sub_p300 = sub_p[sub_p["speed_rpm"] == 300.0]
        sub_nt = sub[sub["fault_code"].isin(S_NON_TPL + P_NON_TPL)]
        sub_a13 = sub[sub["fault_code"].isin(ALL_FAULTS)]
        sub_sp = df_s[df_s["model_key"] == m]

        rec = dict(
            model_key=m,
            H_laser_mae_mm=float(sub_h["err_laser_mm"].mean()),
            H_laser_max_mm=float(sub_h["err_laser_mm"].max()),
            H_false_comp_park_mae_mm=float(sub_h["false_comp_park_mm"].mean()),
            H_false_comp_full_max_mm=float(sub_h["false_comp_full_max_mm"].max()),
            S0_err_R_mae_mm=float(sub_s0["err_R_mm"].mean()),
            P0_err_R_mae_mm=float(sub_p0["err_R_mm"].mean()),
            S1_S6_err_R_mae_mm=float(sub_s["err_R_mm"].mean()),
            P1_P5_err_R_mae_mm=float(sub_p["err_R_mm"].mean()),
            rpm300_P1_P5_err_R_mae_mm=float(sub_p300["err_R_mm"].mean()),
            F_NT_err_R_mae_mm=float(sub_nt["err_R_mm"].mean()),
            F_all_err_R_mae_mm=float(sub_a13["err_R_mm"].mean()),
            two_stage6_laser_mae_mm=float(sub_sp["err_laser_mm"].mean()),
            two_stage6_false_comp_full_max_mm=float(sub_sp["false_comp_full_max_mm"].max()),
        )
        summary_rows.append(rec)
        if m in ref_df.index:
            for col, val in rec.items():
                if col == "model_key":
                    continue
                diff = abs(val - float(ref_df.loc[m, col]))
                if diff > max_table_diff:
                    max_table_diff = diff

    sum_df = pd.DataFrame(summary_rows)
    print("\n=== Reproduced Exp-4 Summary Table (Frozen Dev Scale 50.1355 mm/rev) ===")
    cols_show = ["model_key", "H_laser_mae_mm", "H_false_comp_full_max_mm", "S0_err_R_mae_mm",
                 "P0_err_R_mae_mm", "S1_S6_err_R_mae_mm", "P1_P5_err_R_mae_mm",
                 "rpm300_P1_P5_err_R_mae_mm", "F_NT_err_R_mae_mm", "two_stage6_false_comp_full_max_mm"]
    print(sum_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMax absolute discrepancy vs published results/exp4_main_summary_table.csv: {max_table_diff:.3e} mm")
    assert max_table_diff < 1e-11, f"Reproduction mismatch > 1e-11 mm: {max_table_diff}"

    boot_checks = {}
    if "PG_WIF_FP_Guard" in models:
        sub_pg = df_f[(df_f["model_key"] == "PG_WIF_FP_Guard") & (df_f["fault_code"].isin(S_NON_TPL + P_NON_TPL))]
        for comp in models:
            if comp == "PG_WIF_FP_Guard":
                continue
            sub_b = df_f[(df_f["model_key"] == comp) & (df_f["fault_code"].isin(S_NON_TPL + P_NON_TPL))]
            boot_checks[f"PG_WIF_FP_Guard_vs_{comp}_F_NT"] = paired_cluster_bootstrap(sub_pg, sub_b, "err_R_mm")
        print("\n=== Paired 18-Cluster x 5,000 Bootstrap 95% CIs (F_NT, negative favors PG-WIF + FP-Guard) ===")
        for k, v in boot_checks.items():
            print(f"  {k:52s}: {v['diff_mean_mm']:+8.4f} mm  95% CI [{v['ci95_lo_mm']:+8.4f}, {v['ci95_hi_mm']:+8.4f}]")

    scale_sens = {}
    if check_tape_scale:
        h_rids = [rid for rid, meta in bmap["replays"].items() if meta["is_formal"] and meta["fault_code"] == "H"]
        frozen_mm_rev = float(sens_cfg["primary_effective_mm_per_rev"])
        tape_mult = 50.032447780065 / frozen_mm_rev
        for label, mult in [
            ("static_laser_50p04839", sens_mult),
            ("independent_steel_tape_50p03245", tape_mult),
        ]:
            scale_sens[label] = {}
            for m in [x for x in ("Wheel_Only", "PG_WIF_FP_Guard") if x in models]:
                errs = []
                for rid in h_rids:
                    anc = anchors[bmap["replays"][rid]["blind_leg_id"]]
                    kp = int(anc["park_index"])
                    L_park = float(anc["park_laser_mm"])
                    w_scaled = replays[rid]["w"] * mult
                    y_s = predict_replay_dict(m, replays[rid], configs, w_override=w_scaled)["y"]
                    errs.append(abs(float(y_s[kp]) - L_park))
                scale_sens[label][m] = {"H_laser_mae_mm": float(np.mean(errs)), "H_laser_max_mm": float(np.max(errs))}
        print("\n=== Exp-3 Dual-Scale Healthy Sensitivity (36 Formal Legs) ===")
        for label, heading in [
            ("independent_steel_tape_50p03245", "Independent Class-II steel-tape scale (50.03245 mm/rev, -0.206%)"),
            ("static_laser_50p04839", "Pre-registered static laser scale (50.04839 mm/rev, -0.174%)"),
        ]:
            print(f"  -- {heading} --")
            for m, v in scale_sens[label].items():
                print(f"    {MODEL_DISPLAY_NAMES[m]:24s}: H_laser MAE = {v['H_laser_mae_mm']:.4f} mm, Max = {v['H_laser_max_mm']:.4f} mm")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sum_df.to_csv(out_dir / "reproduced_exp4_summary.csv", index=False)
        (out_dir / "reproduction_report.json").write_text(
            json.dumps({
                "models": list(models),
                "max_abs_diff_vs_published_mm": max_table_diff,
                "bootstrap_checks": boot_checks,
                "dual_scale_sensitivity": scale_sens,
                "elapsed_s": round(time.time() - t0, 2),
            }, indent=2),
            encoding="utf-8",
        )

    print(f"\nALL REPRODUCTION CHECKS PASSED EXACTLY (<1e-11 mm) in {time.time() - t0:.2f}s!")
    return {"max_table_diff": max_table_diff, "bootstrap_checks": boot_checks, "scale_sens": scale_sens}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Exp-4 prospective blind post-realignment benchmark")
    ap.add_argument("--all-17", action="store_true", help="Run all 17 frozen models (default: 7 headline models)")
    ap.add_argument("--models", type=str, default=None, help="Comma-separated subset of canonical model keys")
    ap.add_argument("--out", type=Path, default=None, help="Optional directory to save reproduced CSV/JSON")
    args = ap.parse_args()

    if args.models:
        models = tuple(x.strip() for x in args.models.split(",") if x.strip())
    elif args.all_17:
        models = ALL_17_MODELS
    else:
        models = HEADLINE_7_MODELS

    evaluate_models(models, out_dir=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
