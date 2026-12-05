"""Unified pure-NumPy loader and causal inference engine for all 17 frozen models.

Canonical model families (see `docs/NOMENCLATURE.md`):
  - Proposed & gated/ungated variants: PG_WIF_FP_Guard, PG_WIF_FP_Guard_Strict, PG_WIF_Ungated
  - Odd/Even MLP ablations (no physics-bias head): OE_WIF_FP_Guard, OE_WIF_FP_Guard_Strict, OE_WIF_Ungated
  - Passive, wheel-only & prior fusion baselines: Wheel_Only, Wheel_MLP, Sync_WIF
  - Classical aligned-clock physics baselines: CF_DZ_Tilt, ESKF_ZUPT_Tilt, FDI_Bridge_Tilt,
    CF_DZ_NoTilt, ESKF_ZUPT_NoTilt, FDI_Bridge_NoTilt, CF_DZ_Tilt_FP_Guard, FDI_Bridge_Tilt_FP_Guard.

Zero PyTorch dependency; requires only NumPy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import fail_passive_interlock as FPI
from . import physics_baselines as PB
from . import sync_wif_baseline as SYNC_WIF
from .nomenclature import ALL_17_MODELS, HEADLINE_7_MODELS, MODEL_DISPLAY_NAMES, resolve_model_key

SEEDS = (42, 7, 11, 23, 31)
WHEEL_SCALE_DEV = 1.0069184994201723
BASE_MM_PER_REV = 49.791026702850466
V_MOVE_MIN = 3.0
T_ACTIVE_POST = 0.75


def default_weights_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "weights"


def load_frozen_configs(weights_dir: Path | None = None) -> dict[str, Any]:
    wdir = default_weights_dir() if weights_dir is None else Path(weights_dir)
    pg_wif = [json.loads((wdir / "pg_wif" / f"pg_wif_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    oe_wif = [json.loads((wdir / "oe_wif" / f"oe_wif_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    wheel_mlp = [json.loads((wdir / "wheel_mlp" / f"wheel_mlp_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    sync_wif = json.loads((wdir / "sync_wif" / "sync_wif_ens5.json").read_text(encoding="utf-8"))["members"]
    phys = json.loads((wdir / "physics" / "dev_fitted_physics_baselines.json").read_text(encoding="utf-8"))
    return {
        "PG_WIF": pg_wif,
        "OE_WIF": oe_wif,
        "Wheel_MLP": wheel_mlp,
        "Sync_WIF": sync_wif,
        "PHYS": phys,
    }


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


def predict_wheel_mlp_members(x: dict[str, Any], cfgs: list[dict[str, Any]]) -> np.ndarray:
    """Exact pure-NumPy causal wheel-only ablation (Wheel-MLP, zero IMU usage)."""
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


def predict_wif_ungated(base_name: str, x: dict[str, Any], cfgs: list[dict[str, Any]]) -> np.ndarray:
    """Bit-exact O(1)-per-tick causal ensemble prediction for ungated PG-WIF or OE-WIF."""
    eng = FPI.IncrementalWIFEngine(base_name, cfgs)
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
    mkey = resolve_model_key(model_key)
    w = np.asarray(z["w"] if w_override is None else w_override, dtype=np.float64)
    x_aligned = {
        "q_abs": z["q_abs"], "q": z["q"], "s": z["s"], "h": z["h"], "w": w,
        "interval_prev": z["interval_prev"], "wheel_prev": z["wheel_prev"],
        "lag_left": z["lag_left"], "lag_right": z["lag_right"],
        "I": z["I"], "J": z["J"], "valid": z["valid"],
        "direct_dv": z["direct_dv"], "direct_valid": z["direct_valid"],
        "map_lag_dv": z["map_lag_dv"], "map_lag_support": z["map_lag_support"],
    }

    if mkey == "Wheel_Only":
        return {"y": w.copy(), "states_after": ["PASSIVE_LATCHED"] * len(w), "receipts": None}

    if mkey == "Wheel_MLP":
        return {"y": predict_wheel_mlp_members(x_aligned, configs["Wheel_MLP"]).mean(axis=0), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if mkey == "Sync_WIF":
        x_sync = {
            "q": z["q"], "q_abs": z["q_abs"], "w": w,
            "I": z["ag5_I"], "J": z["ag5_J"], "valid": z["ag5_valid"],
            "map_lag_dv": z["ag5_map_lag_dv"], "map_lag_support": z["ag5_map_lag_support"],
        }
        return {"y": SYNC_WIF.predict_ag5_members(x_sync, configs["Sync_WIF"]).mean(axis=0), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if mkey in ("PG_WIF_Ungated", "OE_WIF_Ungated"):
        base = "PG_WIF" if mkey.startswith("PG_WIF") else "OE_WIF"
        return {"y": predict_wif_ungated(base, x_aligned, configs[base]), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    if mkey in ("CF_DZ_Tilt", "ESKF_ZUPT_Tilt", "FDI_Bridge_Tilt", "CF_DZ_NoTilt", "ESKF_ZUPT_NoTilt", "FDI_Bridge_NoTilt"):
        return {"y": PB.predict_model(mkey, x_aligned, configs["PHYS"][mkey]), "states_after": ["ACTIVE"] * len(w), "receipts": None}

    gated_map = {
        "PG_WIF_FP_Guard": ("PG_WIF", FPI.FP_GUARD_CONFIG, "cw_slow_count_200ms"),
        "PG_WIF_FP_Guard_Strict": ("PG_WIF", FPI.FP_GUARD_STRICT_CONFIG, "cw_slow_count_100ms"),
        "OE_WIF_FP_Guard": ("OE_WIF", FPI.FP_GUARD_CONFIG, "cw_slow_count_200ms"),
        "OE_WIF_FP_Guard_Strict": ("OE_WIF", FPI.FP_GUARD_STRICT_CONFIG, "cw_slow_count_100ms"),
        "CF_DZ_Tilt_FP_Guard": ("CF_DZ_Tilt", FPI.FP_GUARD_CONFIG, "cw_slow_count_200ms"),
        "FDI_Bridge_Tilt_FP_Guard": ("FDI_Bridge_Tilt", FPI.FP_GUARD_CONFIG, "cw_slow_count_200ms"),
    }
    if mkey in gated_map:
        base_model, icfg, slow_key = gated_map[mkey]
        ch_win, max_arr, timing, sh, pi_boot, esp_boot = _build_interlock_inputs_from_npz(z, slow_key)
        return FPI.run_offline_replay_with_interlock(
            base_model, x_aligned, configs, icfg,
            channel_windows=ch_win, max_arrival_ns_list=max_arr,
            timing=timing, shift_interval_ms=sh,
            pi_boot=pi_boot, esp_boot=esp_boot, origin_ns=0,
            collect_receipts=True,
        )

    raise ValueError(f"Unknown frozen model key: {model_key}")
