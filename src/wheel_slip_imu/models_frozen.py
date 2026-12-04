"""Unified pure-NumPy loader and causal inference engine for all 17 frozen models.

Supports:
  - Primary gated & ungated candidates: C3_gated_b1_tuned, C3_gated_spec_v1, C3_ungated,
    C2_gated_b1_tuned, C2_gated_spec_v1, C2_ungated
  - Non-C3/C2 baselines: Wheel, C2_wheel, AG5
  - Classical aligned-clock physics baselines: P1/P2/P3 (with_tilt & no_tilt) and
    interlock-wrapped P1_with_tilt_gated_b1_tuned, P3_with_tilt_gated_b1_tuned.

Zero PyTorch dependency; requires only NumPy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import ag5_legacy as AG5
from . import fail_passive_interlock as FPI
from . import physics_baselines as PB

SEEDS = (42, 7, 11, 23, 31)
WHEEL_SCALE_B1 = 1.0069184994201723
BASE_MM_PER_REV = 49.791026702850466
V_MOVE_MIN = 3.0
T_ACTIVE_POST = 0.75

ALL_17_MODELS: tuple[str, ...] = (
    "C3_gated_b1_tuned",
    "C3_gated_spec_v1",
    "C3_ungated",
    "C2_gated_b1_tuned",
    "C2_gated_spec_v1",
    "C2_ungated",
    "Wheel",
    "C2_wheel",
    "AG5",
    "P1_with_tilt",
    "P2_with_tilt",
    "P3_with_tilt",
    "P1_no_tilt",
    "P2_no_tilt",
    "P3_no_tilt",
    "P1_with_tilt_gated_b1_tuned",
    "P3_with_tilt_gated_b1_tuned",
)


def default_weights_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "weights"


def load_frozen_configs(weights_dir: Path | None = None) -> dict[str, Any]:
    wdir = default_weights_dir() if weights_dir is None else Path(weights_dir)
    c3 = [json.loads((wdir / "C3" / f"C3_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    c2 = [json.loads((wdir / "C2" / f"C2_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    cw = [json.loads((wdir / "C2_wheel" / f"C2_wheel_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    ag5 = json.loads((wdir / "AG5" / "AG4x_ens5_span23_aug.json").read_text(encoding="utf-8"))["members"]
    phys = json.loads((wdir / "physics" / "b1_fitted_configs.json").read_text(encoding="utf-8"))
    return {"C3": c3, "C2": c2, "C2_wheel": cw, "AG5": ag5, "PHYS": phys}


def _wheel_state(x: dict[str, Any]):
    w = np.asarray(x["w"], dtype=np.float64)
    h = np.asarray(x["h"], dtype=np.float64)
    prev = np.asarray(x.get("wheel_prev", x["interval_prev"]), dtype=np.int64)
    n = len(w)
    valid = np.zeros(n, dtype=bool)
    dw = np.zeros(n, dtype=np.float64)
    v = np.full(n, np.nan, dtype=np.float64)
    hist = np.zeros((n, 6), dtype=np.float64)
    buf = np.zeros(6, dtype=np.float64)
    for k in range(1, n):
        p = int(prev[k])
        if 0 <= p < k and np.isfinite(h[k]) and h[k] > 1e-6:
            valid[k] = True
            dw[k] = w[k] - w[p]
            v[k] = dw[k] / h[k]
            buf[1:] = buf[:-1]
            buf[0] = v[k]
        hist[k] = buf
    return valid, dw, v, hist


def predict_c2_wheel_members(x: dict[str, Any], cfgs: list[dict[str, Any]]) -> np.ndarray:
    """Exact pure-NumPy causal wheel-only ablation (C2_wheel, zero IMU usage)."""
    q = np.asarray(x["q_abs"], dtype=np.float64)
    w = np.asarray(x["w"], dtype=np.float64)
    h = np.asarray(x["h"], dtype=np.float64)
    n = len(w)
    if n <= 1:
        return np.tile(w[None, :], (len(cfgs), 1))
    valid, dw, _v, hist = _wheel_state(x)
    U = np.zeros((n, 13), dtype=np.float64)
    E = np.zeros((n, 10), dtype=np.float64)
    active = np.zeros(n, dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    env = np.ones(n, dtype=np.float64)
    first = last = None
    for k in range(1, n):
        v0, v1, v2, v3, v4, v5 = hist[k]
        vmax = float(np.max(np.abs(hist[k])))
        ref = max(10.0, vmax)
        if valid[k] and abs(v0) >= V_MOVE_MIN:
            if first is None:
                first = q[k]
            last = q[k]
        age = 10.0 if last is None else q[k] - last
        active[k] = 1.0 if (last is not None and age <= T_ACTIVE_POST) else 0.0
        dt = min(float(h[k]), 0.5) if valid[k] else 0.0
        scale[k] = max(abs(dw[k]), vmax * dt)
        U[k, :6] = hist[k] / ref
        U[k, 6:11] = np.array([
            v0 - v1, v1 - v2, v2 - v3,
            v0 - 0.25 * (v1 + v2 + v3 + v4),
            v1 - 0.25 * (v2 + v3 + v4 + v5),
        ], dtype=np.float64) / ref
        U[k, 11:13] = np.tanh(hist[k, :2] / 80.0)
        E[k, 0] = np.log1p(vmax / 20.0) / 3.0
        E[k, 1:4] = np.abs(hist[k, :3]) / ref
        E[k, 4:6] = np.abs(U[k, 6:8])
        E[k, 6] = 0.0 if first is None else min(q[k] - first, 3.0) / 3.0
        E[k, 7] = min(age, 1.0)
        E[k, 8] = float(np.clip(dt / 0.2 - 1.0, -1.0, 2.0))
        E[k, 9] = 1.0 if (first is not None and valid[k] and abs(v0) < V_MOVE_MIN) else 0.0

    members_out = []
    for cfg in cfgs:
        un = np.clip(U / np.asarray(cfg["u_scale"], dtype=np.float64), -6.0, 6.0)
        en = np.clip((E - np.asarray(cfg["e_mean"], dtype=np.float64)) / np.asarray(cfg["e_scale"], dtype=np.float64), -6.0, 6.0)
        uu = un @ np.asarray(cfg["W_u"], dtype=np.float64)
        eu = en @ np.asarray(cfg["W_e"], dtype=np.float64) + np.asarray(cfg["b_h"], dtype=np.float64)
        hp, hm = np.tanh(uu + eu), np.tanh(-uu + eu)
        odd, even = 0.5 * (hp - hm), 0.5 * (hp + hm)
        mag = 2.5 * np.tanh((odd @ np.asarray(cfg["w_mag"], dtype=np.float64)) / 2.5)
        zg = np.clip(even @ np.asarray(cfg["w_gate"], dtype=np.float64) + float(cfg["b_gate"]), -30.0, 30.0)
        gate = (1.0 / (1.0 + np.exp(-zg))) ** 2
        dc = np.nan_to_num(active * scale * env * gate * mag, nan=0.0, posinf=0.0, neginf=0.0)
        members_out.append(w - np.r_[0.0, np.cumsum(dc[1:])])
    return np.stack(members_out, axis=0)


def predict_c2_or_c3_ungated(model_name: str, x: dict[str, Any], cfgs: list[dict[str, Any]]) -> np.ndarray:
    """Bit-exact O(1)-per-tick causal ensemble prediction for ungated C2 or C3."""
    eng = FPI.IncrementalC2C3Engine(model_name, cfgs)
    n = len(x["w"])
    y = np.empty(n, dtype=np.float64)
    for k in range(n):
        tick = {
            "q_abs": float(x["q_abs"][k]),
            "w": float(x["w"][k]),
            "h": float(x["h"][k]),
            "interval_prev": int(x["interval_prev"][k]),
            "wheel_prev": int(x["wheel_prev"][k]),
            "lag_left": int(x["lag_left"][k]),
            "lag_right": int(x["lag_right"][k]),
            "map_lag_dv": x["map_lag_dv"][k],
            "map_lag_support": x["map_lag_support"][k],
            "direct_dv": x["direct_dv"][k],
            "direct_valid": x["direct_valid"][k],
        }
        out = eng.step(tick)
        y[k] = float(x["w"][k]) - out["raw_C_ens"]
    return y


def _build_interlock_inputs_from_npz(z: dict[str, Any], slow_key: str):
    n = len(z["q_abs"])
    ch_windows = []
    for k in range(n):
        row = []
        for ch in range(3):
            ma = float(z["cw_max_age_ms"][k, ch])
            row.append(dict(
                fresh_count=int(z["cw_fresh_count"][k, ch]),
                slow_count=int(z[slow_key][k, ch]),
                max_age_ms=None if not np.isfinite(ma) else ma,
                unknown_timing_or_id=bool(z["cw_unknown_timing"][k, ch]),
                seq_hole_in_support=bool(z["cw_seq_hole_in_support"][k, ch]),
            ))
        ch_windows.append(row)
    sh = [(-float(z["shift_half_bound_ms"][k]), +float(z["shift_half_bound_ms"][k])) for k in range(n)]
    timing = {
        "observation_id": z["observation_id"],
        "new_obs": z["new_obs"],
        "arrival": z["arrival"],
    }
    max_arr = [int(v) for v in z["rel_evidence_arrival_upper_ns"]]
    pi_boot = str(z["pi_boot_token"])
    esp_boot = str(z["esp_boot_token"])
    return ch_windows, max_arr, timing, sh, pi_boot, esp_boot


def predict_replay_dict(
    model_key: str,
    z: dict[str, Any],
    configs: dict[str, Any],
    *,
    w_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run any of the 17 frozen models on one blind replay dictionary loaded from `R*.npz`."""
    w = np.asarray(z["w"] if w_override is None else w_override, dtype=np.float64)
    x_aligned = {
        "q_abs": z["q_abs"], "q": z["q"], "s": z["s"], "h": z["h"], "w": w,
        "interval_prev": z["interval_prev"], "wheel_prev": z["wheel_prev"],
        "lag_left": z["lag_left"], "lag_right": z["lag_right"],
        "I": z["I"], "J": z["J"], "valid": z["valid"],
        "direct_dv": z["direct_dv"], "direct_valid": z["direct_valid"],
        "map_lag_dv": z["map_lag_dv"], "map_lag_support": z["map_lag_support"],
    }

    if model_key == "Wheel":
        return {"y": w.copy(), "states_after": ["PASSIVE_LATCHED"] * len(w), "receipts": None}

    if model_key == "C2_wheel":
        return {"y": predict_c2_wheel_members(x_aligned, configs["C2_wheel"]).mean(axis=0), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if model_key == "AG5":
        x_ag5 = {
            "q": z["q"], "q_abs": z["q_abs"], "w": w,
            "I": z["ag5_I"], "J": z["ag5_J"], "valid": z["ag5_valid"],
            "map_lag_dv": z["ag5_map_lag_dv"], "map_lag_support": z["ag5_map_lag_support"],
        }
        return {"y": AG5.predict_ag5_members(x_ag5, configs["AG5"]).mean(axis=0), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if model_key in ("C3_ungated", "C2_ungated"):
        base = model_key.split("_")[0]
        return {"y": predict_c2_or_c3_ungated(base, x_aligned, configs[base]), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if model_key in ("P1_with_tilt", "P2_with_tilt", "P3_with_tilt", "P1_no_tilt", "P2_no_tilt", "P3_no_tilt"):
        return {"y": PB.predict_model(model_key, x_aligned, configs["PHYS"][model_key]), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    gated_map = {
        "C3_gated_b1_tuned": ("C3", FPI.SPEC_V1_B1_TUNED_CONFIG, "cw_slow_count_200ms"),
        "C3_gated_spec_v1": ("C3", FPI.SPEC_V1_CONFIG, "cw_slow_count_100ms"),
        "C2_gated_b1_tuned": ("C2", FPI.SPEC_V1_B1_TUNED_CONFIG, "cw_slow_count_200ms"),
        "C2_gated_spec_v1": ("C2", FPI.SPEC_V1_CONFIG, "cw_slow_count_100ms"),
        "P1_with_tilt_gated_b1_tuned": ("P1_with_tilt", FPI.SPEC_V1_B1_TUNED_CONFIG, "cw_slow_count_200ms"),
        "P3_with_tilt_gated_b1_tuned": ("P3_with_tilt", FPI.SPEC_V1_B1_TUNED_CONFIG, "cw_slow_count_200ms"),
    }
    if model_key in gated_map:
        base_model, icfg, slow_key = gated_map[model_key]
        ch_win, max_arr, timing, sh, pi_boot, esp_boot = _build_interlock_inputs_from_npz(z, slow_key)
        res = FPI.run_offline_replay_with_interlock(
            base_model, x_aligned, configs, icfg,
            channel_windows=ch_win, max_arrival_ns_list=max_arr,
            timing=timing, shift_interval_ms=sh,
            pi_boot=pi_boot, esp_boot=esp_boot, origin_ns=0,
            collect_receipts=True,
        )
        return res

    raise ValueError(f"Unknown frozen model key: {model_key}")
