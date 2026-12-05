"""Exp-7 Step 1: Strictly sensor-only frozen cross-platform replay on 5 M3DGR
wheeled-robot sequences using unmodified PG-WIF + FP-Guard (models_frozen.py:236).

Governance guarantees:
  - ZERO reading of motion-capture references (.txt / .reference.npz).
  - ZERO modification of frozen weights in MST_Wheel_Slip_Public_Repo/weights/.
  - Factory extrinsics strictly from M3DGR-main/calibration.md; static IMU biases
    strictly from the pre-existing Wheel-float01 static commissioning file
    (01_sensor_calibration.json).
  - Explicitly logs every mapped telemetry/guard field and lists every field
    unavailable in external ROS bags (boot tokens, external clock-shift probes,
    live socket ingress watermark).
  - Seals all predictions with SHA-256 digests prior to blind mocap scoring.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import argparse
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "exp7_m3dgr"
PRED_DIR = OUT_DIR / "sealed_predictions"
CAL_BIAS_PATH = REPO / "results" / "exp7_m3dgr" / "m3dgr_static_calibration.json"
SENSORS_DIR = Path("m3dgr_sensors")  # override via --sensors-dir <path>

sys.path.insert(0, str(REPO / "src"))
from wheel_slip_imu import aligned_physics as AP  # noqa: E402
from wheel_slip_imu import fail_passive_interlock as FPI  # noqa: E402
from wheel_slip_imu import models_frozen as MF  # noqa: E402

# Official M3DGR factory extrinsics (M3DGR-main/calibration.md §§1.2, 1.5, 1.6, 1.8)
CAMERA_FORWARD = np.array([0.042873564019253907, 0.023548883729155812, 0.99880293731215963])
CAMERA_TO_AVIA = np.array([
    [0.0502661, -0.0116117, 0.998668],
    [-0.99829, 0.0292847, 0.0505876],
    [-0.0298331, -0.999504, -0.0101199],
])
CAMERA_TO_MID = np.array([
    [0.0981574, 0.514299, 0.851975],
    [-0.995106, 0.0409386, 0.0899349],
    [0.0113748, -0.856633, 0.515801],
])
SENSORS = (
    ("camera", CAMERA_FORWARD / np.linalg.norm(CAMERA_FORWARD), 1.0),
    ("avia", (CAMERA_TO_AVIA @ CAMERA_FORWARD) / np.linalg.norm(CAMERA_TO_AVIA @ CAMERA_FORWARD), 1.0),
    ("mid360", (CAMERA_TO_MID @ CAMERA_FORWARD) / np.linalg.norm(CAMERA_TO_MID @ CAMERA_FORWARD), 9.80665),
)

SEQUENCE_ROLES: list[tuple[str, str]] = [
    ("Wheel-float01", "indoor_wheel_float_static_cal_origin"),
    ("Wheel-float02", "indoor_wheel_float_cross_platform_replay"),
    ("Sha-turn01", "indoor_sharp_turn_cross_condition"),
    ("Sha-turn02", "indoor_sharp_turn_cross_condition"),
    ("Varying-illu02", "indoor_normal_driving_reserved"),
]
SEQUENCES: list[tuple[str, Path, str]] = [(n, SENSORS_DIR / f"{n}.sensors.npz", r) for n, r in SEQUENCE_ROLES]

RELEASE_PERIOD_S = 0.200  # Exact 5 Hz release grid matching frozen rail estimator


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_causal_m3dgr_replay_dict(
    name: str, sensor_path: Path, static_bias_mm_s2: dict[str, float]
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Map an external M3DGR .sensors.npz onto the exact frozen PG-WIF + FP-Guard input schema."""
    obs = np.load(sensor_path, allow_pickle=False)

    wt_unix = np.asarray(obs["odom_t"], dtype=np.float64)
    wa_unix = np.asarray(obs["odom_record_t"], dtype=np.float64)
    w_seq = np.asarray(obs["odom_seq"], dtype=np.int64)
    v_fwd_mm_s = np.asarray(obs["odom_lin"][:, 0], dtype=np.float64) * 1000.0

    # Integrate all 20 Hz body-forward wheel increments over actual ROS header intervals
    raw_dt = np.diff(wt_unix, prepend=wt_unix[0])
    w_full_mm = np.cumsum(raw_dt * v_fwd_mm_s)

    # Common causal time origin across odom + 3 IMU streams
    t_origin = float(max(
        wt_unix[0], wa_unix[0],
        *(float(obs[f"{ch}_t"][0]) for ch, _, _ in SENSORS),
        *(float(obs[f"{ch}_record_t"][0]) for ch, _, _ in SENSORS),
    ))
    t_end = float(min(
        wt_unix[-1], wa_unix[-1],
        *(float(obs[f"{ch}_t"][-1]) for ch, _, _ in SENSORS),
        *(float(obs[f"{ch}_record_t"][-1]) for ch, _, _ in SENSORS),
    ))

    # Relative monotonic timestamps (seconds from t_origin) for exact ns-int conversion
    wt = wt_unix - t_origin
    wa = np.maximum(wa_unix - t_origin, wt)  # guarantee physical causality s <= arrival

    # Exact 5 Hz nominal release clock matching fail_passive_interlock.run_offline_replay_with_interlock
    q0 = RELEASE_PERIOD_S
    n_ticks = int(np.floor((t_end - t_origin - q0) / RELEASE_PERIOD_S)) + 1
    q_abs = q0 + np.arange(n_ticks, dtype=np.float64) * RELEASE_PERIOD_S
    q_rel = q_abs - q_abs[0]

    # Causal latest wheel transaction at each release q_abs[k] (arrival <= q_abs[k])
    s_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    arr_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    h_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    w_arr = np.full(n_ticks, np.nan, dtype=np.float64)
    obs_id = np.full(n_ticks, -1, dtype=np.int64)
    new_obs = np.zeros(n_ticks, dtype=bool)

    last_real_s = np.nan
    last_id = -1
    w0_ref = None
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

    timing = {
        "q_abs": q_abs,
        "s": s_arr,
        "h": h_arr,
        "arrival": arr_arr,
        "observation_id": obs_id,
        "new_obs": new_obs,
    }
    g = AP.geometry(timing)

    # Build 3-channel causal IMU bank (m = header_t - t_origin, u = record_t - t_origin, a = mm/s^2)
    bank = []
    direct_limits = []
    raw_meta_ch = {}
    seq_hole_intervals: list[list[tuple[float, float]]] = [[], [], []]
    raw_ages_ms: list[tuple[np.ndarray, np.ndarray]] = []

    for ch_i, (cname, axis, uf) in enumerate(SENSORS):
        m_unix = np.asarray(obs[f"{cname}_t"], dtype=np.float64)
        u_unix = np.asarray(obs[f"{cname}_record_t"], dtype=np.float64)
        m_ns = np.asarray(obs[f"{cname}_header_ns"], dtype=np.int64)
        u_ns = np.asarray(obs[f"{cname}_record_ns"], dtype=np.int64)
        seq = np.asarray(obs[f"{cname}_seq"], dtype=np.int64)
        acc = np.asarray(obs[f"{cname}_acc"], dtype=np.float64)

        m = m_unix - t_origin
        u = u_unix - t_origin
        nonmono_m = int(np.sum(np.diff(m) < 0))
        nonmono_u = int(np.sum(np.diff(u) < 0))
        if nonmono_m > 0:
            m = np.maximum.accumulate(m)
        if nonmono_u > 0:
            u = np.maximum.accumulate(u)

        a_mm_s2 = (acc @ axis) * uf * 1000.0 - float(static_bias_mm_s2[cname])
        bank.append((m, u, a_mm_s2))

        pos_dt = np.diff(u[u <= min(u[0] + 1.0, q_abs[-1])])
        pos_dt = pos_dt[pos_dt > 0]
        direct_limits.append(max(0.025, 3.0 * float(np.median(pos_dt))) if len(pos_dt) else 0.025)

        age_ms = (u_ns - m_ns) * 1e-6
        raw_ages_ms.append((u, age_ms))
        hole_idx = np.flatnonzero(np.diff(seq) != 1)
        for hi in hole_idx:
            seq_hole_intervals[ch_i].append((float(m[hi]), float(m[hi + 1])))

        raw_meta_ch[cname] = {
            "channel_index": ch_i,
            "forward_unit_axis": axis.tolist(),
            "unit_scale_to_mm_s2": uf * 1000.0,
            "applied_static_bias_mm_s2": float(static_bias_mm_s2[cname]),
            "n_samples": int(len(m)),
            "nonmonotonic_header_fixes": nonmono_m,
            "nonmonotonic_record_fixes": nonmono_u,
            "ros_seq_holes": int(len(hole_idx)),
            "ros_delivery_age_ms_p50": float(np.median(age_ms)),
            "ros_delivery_age_ms_p95": float(np.percentile(age_ms, 95)),
            "ros_delivery_age_ms_max": float(np.max(age_ms)),
        }

    # Exact frozen repo ZOH direct & lag inertial moment computation
    dfeat = AP.direct_features(g, bank, np.asarray(direct_limits, dtype=np.float64))
    lfeat = AP.lag_features(g, bank, shift_ms=0)

    # Build causal per-release channel windows for FP-Guard directly from ROS timestamps & seq
    cw_fresh = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_slow_200 = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_slow_100 = np.zeros((n_ticks, 3), dtype=np.int64)
    cw_max_age = np.full((n_ticks, 3), np.nan, dtype=np.float64)
    cw_unknown = np.zeros((n_ticks, 3), dtype=bool)
    cw_seq_hole = np.zeros((n_ticks, 3), dtype=bool)
    rel_arr_upper_ns = np.zeros(n_ticks, dtype=np.int64)

    for k in range(n_ticks):
        cut = float(q_abs[k])
        prev_cut = float(q_abs[k - 1]) if k > 0 else float(q_abs[0] - RELEASE_PERIOD_S)
        # Support intervals at tick k
        sup_ints: list[tuple[float, float]] = []
        ll, lr = int(g["lag_left"][k]), int(g["lag_right"][k])
        if ll >= 0 and lr >= 0 and g["interval_prev"][ll] >= 0:
            t_lo, t_hi = float(s_arr[g["interval_prev"][ll]]), float(s_arr[lr])
            if np.isfinite(t_lo) and np.isfinite(t_hi):
                sup_ints.append((t_lo, t_hi))
        pk = int(g["interval_prev"][k])
        if pk >= 0 and np.isfinite(s_arr[pk]) and np.isfinite(s_arr[k]):
            sup_ints.append((float(s_arr[pk]), float(s_arr[k])))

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
            # Check seq holes overlapping support intervals
            for h_lo, h_hi in seq_hole_intervals[ch_i]:
                if any(h_hi >= s_lo and h_lo <= s_hi for s_lo, s_hi in sup_ints):
                    cw_seq_hole[k, ch_i] = True
                    break
        rel_arr_upper_ns[k] = min(int(round(cut * 1e9)), int(round(k_max_u * 1e9)))

    replay_z = {
        "q_abs": q_abs,
        "q": q_rel,
        "s": s_arr,
        "h": h_arr,
        "w": w_arr,
        "arrival": arr_arr,
        "observation_id": obs_id,
        "new_obs": new_obs,
        "interval_prev": g["interval_prev"],
        "wheel_prev": g["interval_prev"],
        "lag_left": g["lag_left"],
        "lag_right": g["lag_right"],
        "I": dfeat["I"],
        "J": dfeat["J"],
        "valid": dfeat["valid"],
        "direct_dv": dfeat["direct_dv"],
        "direct_valid": dfeat["direct_valid"],
        "map_lag_dv": lfeat["map_lag_dv"],
        "map_lag_support": lfeat["map_lag_support"],
        "cw_fresh_count": cw_fresh,
        "cw_slow_count_200ms": cw_slow_200,
        "cw_slow_count_100ms": cw_slow_100,
        "cw_max_age_ms": cw_max_age,
        "cw_unknown_timing": cw_unknown,
        "cw_seq_hole_in_support": cw_seq_hole,
        "shift_half_bound_ms": np.zeros(n_ticks, dtype=np.float64),
        "rel_evidence_arrival_upper_ns": rel_arr_upper_ns,
        "pi_boot_token": "m3dgr_ros_host",
        "esp_boot_token": "m3dgr_imu_bus",
    }

    adapter_meta = {
        "sequence": name,
        "t_origin_unix_s": t_origin,
        "duration_s": float(q_abs[-1] - q_abs[0]),
        "n_5hz_releases": int(n_ticks),
        "wheel_source": "M3DGR /odom odom_lin[:,0] integrated over actual odom_t (20 Hz -> 5 Hz causal latest poll)",
        "imu_channels": raw_meta_ch,
        "unavailable_external_guard_fields": {
            "pi_boot_token_and_esp_boot_token": "Not present in single-host ROS bag; fixed nominal session tokens passed (BOOT_MISMATCH not exercised).",
            "clock_shift_probe_envelope": "No external UDP/NTP clock-shift probes in ROS bag; shift_interval_ms=(0.0, 0.0) passed (CLOCK_SHIFT >15 ms not externally exercised; audited in Exp-5).",
            "live_ingress_watermark": "Offline ROS bag playback; ingress_watermark_ns set equal to causal cutoff_ns.",
        },
        "exercised_external_guard_contracts": [
            "CUTOFF_INVALID", "WHEEL_INVALID", "GAP_FRESH_CHANNELS", "GAP_SEQ_HOLE",
            "BACKLOG_SLOW_FRACTION", "BACKLOG_HARD_AGE", "LAG_CONSENSUS_LOW",
            "TWO_CH_DISAGREE_LAG", "TWO_CH_DISAGREE_DIRECT",
        ],
    }
    return replay_z, t_origin, adapter_meta


def run_prearmed_fp_guard(
    base_model: str, z: dict[str, Any], configs: dict[str, Any], icfg: dict[str, Any], slow_key: str
) -> dict[str, Any]:
    """Diagnostic variant: identical frozen PG-WIF + identical 13 FP-Guard contracts,
    initialized in ACTIVE at k=0 (reflecting a robot already armed at stationary boot
    prior to mid-motion ROS bag start). Still enforces all 13 runtime trip rules and
    stationary-only re-anchoring after any runtime trip!
    """
    ch_win, max_arr, timing, sh, pi_boot, esp_boot = MF._build_interlock_inputs_from_npz(z, slow_key)
    q_abs = np.asarray(z["q_abs"], dtype=np.float64)
    n = len(q_abs)
    wrapper = FPI.FailPassiveInterlockWrapper(
        base_model, configs, icfg, pi_boot=pi_boot, esp_boot=esp_boot, origin_ns=0,
    )
    # Start ACTIVE (pre-bag armed session) without changing any weight or guard rule
    wrapper.state = "ACTIVE"
    wrapper.epoch_active = True

    y_ens = np.empty(n, dtype=np.float64)
    states_after: list[str] = []
    reason_lists: list[list[str]] = []
    period_ns = int(wrapper.cfg["release_period_ms"]) * 1_000_000
    first_ns = int(round(float(q_abs[0]) * 1e9))

    for k in range(n):
        cutoff_ns = first_ns + k * period_ns
        tx_id = int(timing["observation_id"][k])
        new_obs = bool(timing["new_obs"][k])
        w_arr_ns = int(round(float(timing["arrival"][k]) * 1e9)) if np.isfinite(timing["arrival"][k]) else cutoff_ns
        max_used = min(cutoff_ns, max(int(max_arr[k]), w_arr_ns))
        obs_tick = {
            key: (float(z[key][k]) if key in ("q_abs", "q", "s", "h", "w")
                  else int(z[key][k]) if key in ("interval_prev", "wheel_prev", "lag_left", "lag_right")
                  else z[key][k])
            for key in ("q_abs", "q", "s", "h", "w", "interval_prev", "wheel_prev",
                        "lag_left", "lag_right", "I", "J", "valid",
                        "map_lag_dv", "map_lag_support", "direct_dv", "direct_valid")
        }
        tick = {
            "release_index": k,
            "pi_boot": pi_boot,
            "esp_boot": esp_boot,
            "cutoff_ns": cutoff_ns,
            "ingress_watermark_ns": cutoff_ns,
            "max_used_arrival_ns": max_used,
            "wheel": {
                "transaction_id": tx_id,
                "valid": tx_id >= 0 and np.isfinite(z["w"][k]) and np.isfinite(z["s"][k]),
                "new_obs": new_obs,
                "w_mm": float(z["w"][k]),
                "s_s": float(z["s"][k]),
                "h_s": float(z["h"][k]),
                "interval_prev": int(z["interval_prev"][k]),
                "arrival_ns": w_arr_ns,
            },
            "obs_tick": obs_tick,
            "channel_window": ch_win[k],
            "clock": {
                "shift_interval_ms": sh[k],
                "unknown_mapping": False,
                "unbounded_drift": False,
                "stale_sync": False,
                "boot_changed": False,
            },
            "receipt_timing": {"compute_done_ns": None, "published_ns": None, "publication_ack": None},
        }
        yk, _, rec = wrapper.step(tick)
        y_ens[k] = yk
        states_after.append(rec["state_after"])
        reason_lists.append(rec["reason_bits"])

    return {
        "y": y_ens,
        "states_after": states_after,
        "reasons": reason_lists,
        "latch_fraction_all": float(np.mean([s != "ACTIVE" for s in states_after])),
    }


def summarize_guard(out: dict[str, Any]) -> dict[str, Any]:
    states = out.get("states_after", [])
    n = len(states)
    reasons = out.get("reasons") or [[] for _ in range(n)]
    rcount = Counter(r for rlist in reasons for r in rlist)
    active_n = sum(1 for s in states if s == "ACTIVE")
    armed_n = sum(1 for s in states if s == "ARMED_AT_ANCHOR")
    latched_n = sum(1 for s in states if s == "PASSIVE_LATCHED")
    return {
        "n_ticks": n,
        "active_ticks": active_n,
        "armed_ticks": armed_n,
        "passive_latched_ticks": latched_n,
        "active_fraction": active_n / n if n else 0.0,
        "fallback_to_wheel_fraction": (n - active_n) / n if n else 1.0,
        "tripped_ticks": sum(1 for rlist in reasons if len(rlist) > 0),
        "reason_bit_counts": dict(rcount.most_common()),
    }


def main() -> None:
    global OUT_DIR, PRED_DIR, CAL_BIAS_PATH, SENSORS_DIR, SEQUENCES
    ap = argparse.ArgumentParser(description="Exp-7 frozen M3DGR cross-platform replay (sensor-only)")
    ap.add_argument("--sensors-dir", type=Path, default=SENSORS_DIR, help="Directory holding <Seq>.sensors.npz files")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for sealed predictions")
    ap.add_argument("--cal-bias", type=Path, default=CAL_BIAS_PATH, help="Static bias calibration JSON")
    args = ap.parse_args()
    SENSORS_DIR, OUT_DIR, PRED_DIR, CAL_BIAS_PATH = args.sensors_dir, args.out_dir, args.out_dir / "sealed_predictions", args.cal_bias
    SEQUENCES = [(n, SENSORS_DIR / f"{n}.sensors.npz", r) for n, r in SEQUENCE_ROLES]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    static_bias = json.loads(CAL_BIAS_PATH.read_text(encoding="utf-8"))
    configs = MF.load_frozen_configs()

    models_standard = [
        "Wheel_Only",
        "PG_WIF_FP_Guard",          # Exact frozen C3_gated_b1_tuned (cold-start)
        "PG_WIF_FP_Guard_Strict",   # Fixed-spec thresholds (cold-start)
        "PG_WIF_Ungated",           # Frozen PG-WIF without FP-Guard (100% active)
        "OE_WIF_FP_Guard",          # Head-A-only + FP-Guard (cold-start)
        "OE_WIF_Ungated",           # Head-A-only without FP-Guard
        "ESKF_ZUPT_NoTilt",         # Classical physics baseline (no rail spatial table)
        "FDI_Bridge_NoTilt",        # Classical physics baseline (no rail spatial table)
        "CF_DZ_NoTilt",             # Classical physics baseline (no rail spatial table)
    ]

    manifest: dict[str, Any] = {
        "protocol": "Exp-7 Frozen Cross-Platform Replay on M3DGR (zero retraining, zero mocap read)",
        "frozen_model_entrypoint": "MST_Wheel_Slip_Public_Repo/src/wheel_slip_imu/models_frozen.py:predict_replay_dict",
        "static_bias_source": str(CAL_BIAS_PATH),
        "sequences": {},
    }

    for name, spath, role in SEQUENCES:
        z, t_origin, adapter_meta = build_causal_m3dgr_replay_dict(name, spath, static_bias)
        pred_arrays: dict[str, Any] = {
            "t_unix_s": t_origin + z["s"],
            "q_unix_s": t_origin + z["q_abs"],
            "w_mm": z["w"],
        }
        guard_diag: dict[str, Any] = {}

        for mk in models_standard:
            out = MF.predict_replay_dict(mk, z, configs)
            pred_arrays[f"y_{mk}"] = np.asarray(out["y"], dtype=np.float64)
            if mk in ("PG_WIF_FP_Guard", "PG_WIF_FP_Guard_Strict", "OE_WIF_FP_Guard"):
                guard_diag[mk] = summarize_guard(out)

        # Also run pre-armed diagnostic for PG-WIF + FP-Guard & fixed-spec (isolates runtime latching on mid-motion bags)
        out_pa = run_prearmed_fp_guard("PG_WIF", z, configs, FPI.FP_GUARD_CONFIG, "cw_slow_count_200ms")
        pred_arrays["y_PG_WIF_FP_Guard_PreArmed"] = np.asarray(out_pa["y"], dtype=np.float64)
        guard_diag["PG_WIF_FP_Guard_PreArmed"] = summarize_guard(out_pa)

        out_pa_st = run_prearmed_fp_guard("PG_WIF", z, configs, FPI.FP_GUARD_STRICT_CONFIG, "cw_slow_count_100ms")
        pred_arrays["y_PG_WIF_FP_Guard_Strict_PreArmed"] = np.asarray(out_pa_st["y"], dtype=np.float64)
        guard_diag["PG_WIF_FP_Guard_Strict_PreArmed"] = summarize_guard(out_pa_st)

        out_npz = PRED_DIR / f"{name}.frozen_preds.npz"
        np.savez_compressed(out_npz, **pred_arrays)

        # Quick sensor-only summary (peak correction applied vs wheel)
        corr_summary = {}
        for k_arr, arr in pred_arrays.items():
            if k_arr.startswith("y_"):
                mk = k_arr[2:]
                dc = z["w"] - arr
                corr_summary[mk] = {
                    "max_abs_cum_corr_mm": float(np.nanmax(np.abs(dc))),
                    "final_cum_corr_mm": float(dc[-1]),
                    "nan_count": int(np.sum(~np.isfinite(arr))),
                }

        manifest["sequences"][name] = {
            "role": role,
            "sensor_npz_sha256": sha256_file(spath),
            "sealed_pred_npz": out_npz.name,
            "sealed_pred_sha256": sha256_file(out_npz),
            "adapter_metadata": adapter_meta,
            "guard_diagnostics": guard_diag,
            "sensor_only_correction_summary": corr_summary,
        }
        g_cold = guard_diag["PG_WIF_FP_Guard"]
        g_pre = guard_diag["PG_WIF_FP_Guard_PreArmed"]
        print(
            f"[SEALED] {name:15s} | n={adapter_meta['n_5hz_releases']:3d} | "
            f"ColdStart ACTIVE={g_cold['active_fraction']*100:5.1f}% (reasons={g_cold['reason_bit_counts']}) | "
            f"PreArmed ACTIVE={g_pre['active_fraction']*100:5.1f}% (reasons={g_pre['reason_bit_counts']})"
        )

    man_path = OUT_DIR / "sealed_replay_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest sealed at: {man_path}")


if __name__ == "__main__":
    main()
