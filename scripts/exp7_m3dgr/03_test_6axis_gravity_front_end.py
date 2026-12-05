"""Exp-7b Diagnostic: Strictly causal 6-axis IMU gravity-vector removal front-end
(Mahony/complementary tilt filter using ONLY each IMU's own 3-axis acc + gyro,
ZERO mocap, ZERO wheel feedback, ZERO weight changes to frozen PG-WIF + FP-Guard).

Purpose: Test the exact physical hypothesis that the 1,300-9,565 mm drift of
all 1-D velocity integrators (PG-WIF without guard, ESKF, FDI, CF-DZ) in Exp-7a
arises specifically from uncompensated 3-D pitch/floor-slope gravity projection
g*sin(theta) (~1.0-3.2 deg = 170-546 mm/s^2), rather than neural weight failure.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import argparse
REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO / "results" / "exp7_m3dgr"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

m_rep = importlib.import_module("01_run_frozen_m3dgr_replay")
m_scr = importlib.import_module("02_score_m3dgr_blind")
from wheel_slip_imu import aligned_physics as AP  # noqa: E402
from wheel_slip_imu import fail_passive_interlock as FPI  # noqa: E402
from wheel_slip_imu import models_frozen as MF  # noqa: E402


def causal_gravity_free_acc(
    t: np.ndarray, acc_m_s2: np.ndarray, gyro_rad_s: np.ndarray, kp: float = 0.5
) -> np.ndarray:
    """Standard textbook strictly causal complementary gravity direction observer
    on S^2 using ONLY raw 3-axis accelerometer and 3-axis gyroscope.

    Tracks unit gravity-reaction vector u_g(t) (direction of specific force at rest)
    via:
      du_g/dt = -omega x u_g + kp * (a_hat - u_g)   (projected back onto S^2)
    and returns gravity-subtracted linear acceleration:
      a_lin(t) = acc(t) - g_mag * u_g(t),
    where g_mag is initialized from the initial static norm (or 9.80665 m/s^2).
    """
    n = len(t)
    # Initialize unit specific-force direction from first 0.25 s (causal startup)
    n0 = min(n, max(1, int(np.searchsorted(t, t[0] + 0.25))))
    g0_vec = np.mean(acc_m_s2[:n0], axis=0)
    g_mag = float(np.linalg.norm(g0_vec))
    if not np.isfinite(g_mag) or g_mag < 5.0:
        g_mag = 9.80665
        u = np.array([0.0, -1.0, 0.0])
    else:
        u = g0_vec / g_mag

    a_lin = np.empty_like(acc_m_s2)
    a_lin[0] = acc_m_s2[0] - g_mag * u

    for k in range(1, n):
        dt = float(t[k] - t[k - 1])
        if dt <= 0.0 or dt > 0.1:
            dt = 0.005
        # Gyroscope strapdown propagation of body-frame specific-force unit vector:
        # In body frame, a constant world vector rotates by -omega x u
        w = gyro_rad_s[k - 1]
        u_pred = u - np.cross(w, u) * dt
        un = np.linalg.norm(u_pred)
        if un > 1e-9:
            u_pred /= un
        # Complementary accelerometer tilt correction (gated down when |a| deviates strongly from g)
        a_norm = float(np.linalg.norm(acc_m_s2[k]))
        if 0.75 * g_mag <= a_norm <= 1.25 * g_mag:
            a_hat = acc_m_s2[k] / a_norm
            alpha = min(0.5, kp * dt)
            u = (1.0 - alpha) * u_pred + alpha * a_hat
            u /= np.linalg.norm(u)
        else:
            u = u_pred
        a_lin[k] = acc_m_s2[k] - g_mag * u
    return a_lin


def build_gravity_free_replay_dict(name: str, sensor_path: Path, kp: float = 0.5) -> tuple[dict[str, Any], float]:
    obs = np.load(sensor_path, allow_pickle=False)
    wt_unix = np.asarray(obs["odom_t"], dtype=np.float64)
    wa_unix = np.asarray(obs["odom_record_t"], dtype=np.float64)
    w_seq = np.asarray(obs["odom_seq"], dtype=np.int64)
    v_fwd_mm_s = np.asarray(obs["odom_lin"][:, 0], dtype=np.float64) * 1000.0
    raw_dt = np.diff(wt_unix, prepend=wt_unix[0])
    w_full_mm = np.cumsum(raw_dt * v_fwd_mm_s)

    t_origin = float(max(
        wt_unix[0], wa_unix[0],
        *(float(obs[f"{ch}_t"][0]) for ch, _, _ in m_rep.SENSORS),
        *(float(obs[f"{ch}_record_t"][0]) for ch, _, _ in m_rep.SENSORS),
    ))
    t_end = float(min(
        wt_unix[-1], wa_unix[-1],
        *(float(obs[f"{ch}_t"][-1]) for ch, _, _ in m_rep.SENSORS),
        *(float(obs[f"{ch}_record_t"][-1]) for ch, _, _ in m_rep.SENSORS),
    ))
    wt = wt_unix - t_origin
    wa = np.maximum(wa_unix - t_origin, wt)

    q0 = m_rep.RELEASE_PERIOD_S
    n_ticks = int(np.floor((t_end - t_origin - q0) / m_rep.RELEASE_PERIOD_S)) + 1
    q_abs = q0 + np.arange(n_ticks, dtype=np.float64) * m_rep.RELEASE_PERIOD_S
    q_rel = q_abs - q_abs[0]

    s_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    arr_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    h_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    w_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    obs_id = np.full(n_ticks, -1, dtype=np.int64)
    new_obs = np.zeros(n_ticks, dtype=bool)
    last_real_s, last_id, w0_ref = np.nan, -1, None
    for k in range(n_ticks):
        idx = int(np.searchsorted(wa, q_abs[k], side="right")) - 1
        if idx < 0:
            continue
        cur_id = int(w_seq[idx])
        if w0_ref is None:
            w0_ref = float(w_full_mm[idx])
        obs_id[k] = cur_id
        s_arr[k] = float(wt[idx])
        arr_arr[k] = float(wa[idx])
        w_arr[k] = float(w_full_mm[idx] - w0_ref)
        if last_id < 0 or cur_id != last_id:
            new_obs[k] = True
            if last_id >= 0 and np.isfinite(last_real_s) and s_arr[k] > last_real_s:
                h_arr[k] = s_arr[k] - last_real_s
            last_real_s = s_arr[k]
            last_id = cur_id

    timing = {"q_abs": q_abs, "s": s_arr, "h": h_arr, "arrival": arr_arr, "observation_id": obs_id, "new_obs": new_obs}
    g = AP.geometry(timing)

    bank, direct_limits, raw_ages_ms = [], [], []
    for cname, axis, uf in m_rep.SENSORS:
        m = np.maximum.accumulate(np.asarray(obs[f"{cname}_t"], dtype=np.float64) - t_origin)
        u = np.maximum.accumulate(np.asarray(obs[f"{cname}_record_t"], dtype=np.float64) - t_origin)
        acc_m_s2 = np.asarray(obs[f"{cname}_acc"], dtype=np.float64) * uf
        gyro_rad_s = np.asarray(obs[f"{cname}_gyro"], dtype=np.float64)
        a_lin_m_s2 = causal_gravity_free_acc(m, acc_m_s2, gyro_rad_s, kp=kp)
        a_mm_s2 = (a_lin_m_s2 @ axis) * 1000.0
        bank.append((m, u, a_mm_s2))
        pos_dt = np.diff(u[u <= min(u[0] + 1.0, q_abs[-1])])
        pos_dt = pos_dt[pos_dt > 0]
        direct_limits.append(max(0.025, 3.0 * float(np.median(pos_dt))) if len(pos_dt) else 0.025)
        age_ms = (np.asarray(obs[f"{cname}_record_ns"], dtype=np.int64) - np.asarray(obs[f"{cname}_header_ns"], dtype=np.int64)) * 1e-6
        raw_ages_ms.append((u, age_ms))

    dfeat = AP.direct_features(g, bank, np.asarray(direct_limits, dtype=np.float64))
    lfeat = AP.lag_features(g, bank, shift_ms=0)

    cw_fresh = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_slow_200 = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_slow_100 = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_max_age = np.full((n_ticks, 3), np.nan, dtype=np.float64)
    rel_arr_upper_ns = np.zeros(n_ticks, dtype=np.int64)
    for k in range(n_ticks):
        cut = float(q_abs[k])
        prev_cut = float(q_abs[k - 1]) if k > 0 else float(q_abs[0] - m_rep.RELEASE_PERIOD_S)
        k_max_u = arr_arr[k] if np.isfinite(arr_arr[k]) else 0.0
        for ch_i in range(3):
            u_ch, age_ch = raw_ages_ms[ch_i]
            lo_i = int(np.searchsorted(u_ch, prev_cut, side="right"))
            hi_i = int(np.searchsorted(u_ch, cut, side="right"))
            if hi_i > 0:
                k_max_u = max(k_max_u, float(u_ch[hi_i - 1]))
            if hi_i > lo_i:
                ages = age_ch[lo_i:hi_i]
                cw_fresh[k, ch_i] = int(len(ages))
                cw_slow_200[k, ch_i] = int(np.sum(ages > 200.0))
                cw_slow_100[k, ch_i] = int(np.sum(ages > 100.0))
                cw_max_age[k, ch_i] = float(np.max(ages))
        rel_arr_upper_ns[k] = min(int(round(cut * 1e9)), int(round(k_max_u * 1e9)))

    z = {
        "q_abs": q_abs, "q": q_rel, "s": s_arr, "h": h_arr, "w": w_arr,
        "arrival": arr_arr, "observation_id": obs_id, "new_obs": new_obs,
        "interval_prev": g["interval_prev"], "wheel_prev": g["interval_prev"],
        "lag_left": g["lag_left"], "lag_right": g["lag_right"],
        "I": dfeat["I"], "J": dfeat["J"], "valid": dfeat["valid"],
        "direct_dv": dfeat["direct_dv"], "direct_valid": dfeat["direct_valid"],
        "map_lag_dv": lfeat["map_lag_dv"], "map_lag_support": lfeat["map_lag_support"],
        "cw_fresh_count": cw_fresh, "cw_slow_count_200ms": cw_slow_200, "cw_slow_count_100ms": cw_slow_100,
        "cw_max_age_ms": cw_max_age, "cw_unknown_timing": np.zeros((n_ticks, 3), dtype=bool),
        "cw_seq_hole_in_support": np.zeros((n_ticks, 3), dtype=bool),
        "shift_half_bound_ms": np.zeros(n_ticks, dtype=np.float64),
        "rel_evidence_arrival_upper_ns": rel_arr_upper_ns,
        "pi_boot_token": "m3dgr_ros_host", "esp_boot_token": "m3dgr_imu_bus",
    }
    return z, t_origin


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Exp-7b causal 6-axis gravity subtraction diagnostic")
    ap.add_argument("--sensors-dir", type=Path, default=Path("m3dgr_sensors"), help="Directory holding <Seq>.sensors.npz")
    ap.add_argument("--mocap-dir", type=Path, default=Path("m3dgr_mocap"), help="Directory holding <Seq>.txt")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory")
    args = ap.parse_args()
    OUT_DIR = args.out_dir
    m_rep.SEQUENCES = [(n, args.sensors_dir / f"{n}.sensors.npz", r) for n, r in m_rep.SEQUENCE_ROLES]
    m_scr.MOCAP_PATHS = {n: args.mocap_dir / f"{n}.txt" for n in m_scr.SEQ_NAMES}
    cal = json.loads(m_scr.SCORE_CAL_PATH.read_text(encoding="utf-8"))
    heading_rad = float(cal["heading_offset_rad"])
    configs = MF.load_frozen_configs()

    models = ["Wheel_Only", "PG_WIF_FP_Guard", "PG_WIF_Ungated", "OE_WIF_Ungated", "ESKF_ZUPT_NoTilt", "FDI_Bridge_NoTilt", "CF_DZ_NoTilt"]
    pred_dir_g = OUT_DIR / "sealed_predictions_6axis_grav"
    pred_dir_g.mkdir(parents=True, exist_ok=True)

    print("=== Exp-7b: Strictly Causal 6-Axis Gravity-Free Front-End (kp=0.5, ZERO retraining) ===")
    print(f"{'Sequence':15s} | {'n5s':3s} | {'Wheel':8s} | {'PG+Guard':8s} | {'Act%':5s} | {'PG(noG)':8s} | {'OE(noG)':8s} | {'ESKF':8s} | {'FDI':8s} | {'CF-DZ':8s}")
    print("-" * 114)

    summary_out: dict[str, Any] = {}
    for name, spath, _ in m_rep.SEQUENCES:
        z, t_origin = build_gravity_free_replay_dict(name, spath, kp=0.5)
        arrays: dict[str, Any] = {"t_unix_s": t_origin + z["s"], "w_mm": z["w"]}
        act_frac = 0.0
        reasons = {}
        for mk in models:
            out = MF.predict_replay_dict(mk, z, configs)
            arrays[f"y_{mk}"] = np.asarray(out["y"], dtype=np.float64)
            if mk == "PG_WIF_FP_Guard":
                gd = m_rep.summarize_guard(out)
                act_frac = gd["active_fraction"]
                reasons = gd["reason_bit_counts"]
        np.savez_compressed(pred_dir_g / f"{name}.frozen_preds.npz", **arrays)

        # Score directly against independent mocap using identical 5s window logic
        old_dir = m_scr.PRED_DIR
        old_models = m_scr.MODELS
        m_scr.PRED_DIR = pred_dir_g
        m_scr.MODELS = models
        rows_5s, summ = m_scr.score_sequence(name, heading_rad)
        m_scr.PRED_DIR = old_dir
        m_scr.MODELS = old_models

        summ["fp_guard_active_fraction"] = act_frac
        summ["fp_guard_fallback_fraction"] = 1.0 - act_frac
        summ["fp_guard_reason_counts"] = reasons
        summary_out[name] = summ
        a5 = summ["all_5s"]
        print(
            f"{name:15s} | {a5['n_windows']:3d} | "
            f"{a5['Wheel_Only']['mae_mm']:8.2f} | "
            f"{a5['PG_WIF_FP_Guard']['mae_mm']:8.2f} | "
            f"{act_frac*100:5.1f} | "
            f"{a5['PG_WIF_Ungated']['mae_mm']:8.2f} | "
            f"{a5['OE_WIF_Ungated']['mae_mm']:8.2f} | "
            f"{a5['ESKF_ZUPT_NoTilt']['mae_mm']:8.2f} | "
            f"{a5['FDI_Bridge_NoTilt']['mae_mm']:8.2f} | "
            f"{a5['CF_DZ_NoTilt']['mae_mm']:8.2f}"
        )

    print("\n--- Exp-7b High-Slip Windows (|Wheel err| > 100 mm) ---")
    for name in summary_out:
        sub = summary_out[name]["wheel_slip_5s_gt100mm"]
        if sub["n_windows"] == 0:
            continue
        print(
            f"{name:15s} (n={sub['n_windows']:2d}): Wheel={sub['Wheel_Only']['mae_mm']:7.2f} | "
            f"PG(noG)={sub['PG_WIF_Ungated']['mae_mm']:7.2f} (better={sub['PG_WIF_Ungated']['better_gt_1mm']}/{sub['n_windows']}) | "
            f"OE(noG)={sub['OE_WIF_Ungated']['mae_mm']:7.2f} | "
            f"ESKF={sub['ESKF_ZUPT_NoTilt']['mae_mm']:7.2f} | FDI={sub['FDI_Bridge_NoTilt']['mae_mm']:7.2f}"
        )

    print("\n--- Exp-7b Wheel-Accurate Windows (|Wheel err| <= 50 mm) ---")
    for name in summary_out:
        sub = summary_out[name]["wheel_accurate_5s_le50mm"]
        if sub["n_windows"] == 0:
            continue
        print(
            f"{name:15s} (n={sub['n_windows']:2d}): Wheel={sub['Wheel_Only']['mae_mm']:6.2f} | "
            f"PG(noG)={sub['PG_WIF_Ungated']['mae_mm']:6.2f} | "
            f"OE(noG)={sub['OE_WIF_Ungated']['mae_mm']:6.2f} | "
            f"ESKF={sub['ESKF_ZUPT_NoTilt']['mae_mm']:6.2f} | FDI={sub['FDI_Bridge_NoTilt']['mae_mm']:6.2f}"
        )

    (OUT_DIR / "exp7b_6axis_gravity_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
