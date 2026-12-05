"""Independent outer fail-passive safety interlock (schema WS6-fail-passive-1).

Strictly wraps frozen candidate models (C3, C2, and optional diagnostics P1_with_tilt,
P3_with_tilt) without altering any frozen internal weights or parameters.

Key architectural guarantees:
  1. Whitelisted causal inputs only (zero laser, zero H/F twin, zero future samples,
     zero G frames, zero slot IDs, zero setpoints).
  2. Unified streaming tick-by-tick interface (`step`) used identically for live/raw-adapter
     streaming and offline red-team replay.
  3. O(1)-per-tick causal incremental engine for frozen C3 and C2 ensembles, verified
     bit-exact (< 1e-12 mm) against the independent WS5 NumPy output head.
  4. Simultaneous multi-reason trigger detection before publication:
     boot mismatch, cutoff invalid, wheel invalid, ingress watermark unavailable,
     clock shift envelope, fresh-channel gap, unresolved sequence hole, per-release
     slow-frame backlog fraction, hard frame age, lag consensus < 2, and two-channel
     gain-calibrated disagreement on lag or direct branches.
  5. Zero-jump passive emission (`DeltaC = 0`, `C_k = C_last`, `y_k = w_k - C_last`),
     explicit both-head suppression (`physical_head_emit = False`,
     `residual_mlp_emit = False`, `voting = False`), strict `no_catch_up`, and
     three-state re-anchor machine (`PASSIVE_LATCHED -> ARMED_AT_ANCHOR -> ACTIVE`).
  6. Full 20-field online publication receipt with strict same-boot verifier; offline
     replay preserves `compute_done_ns = None`, `published_ns = None`,
     `publication_ack = None` (never fabricates live real-time evidence).
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent

# Canonical reason bit definitions (bitmask + stable string labels)
REASON_BITS: dict[str, int] = {
    "BOOT_MISMATCH": 1 << 0,
    "CUTOFF_INVALID": 1 << 1,
    "WHEEL_INVALID": 1 << 2,
    "INGRESS_WATERMARK_UNAVAILABLE": 1 << 3,
    "CLOCK_SHIFT": 1 << 4,
    "GAP_FRESH_CHANNELS": 1 << 5,
    "GAP_SEQ_HOLE": 1 << 6,
    "BACKLOG_SLOW_FRACTION": 1 << 7,
    "BACKLOG_HARD_AGE": 1 << 8,
    "BACKLOG_UNKNOWN_TIMING": 1 << 9,
    "LAG_CONSENSUS_LOW": 1 << 10,
    "TWO_CH_DISAGREE_LAG": 1 << 11,
    "TWO_CH_DISAGREE_DIRECT": 1 << 12,
}

# Exact verbatim WS6-fail-passive-1 pre-registered specification
SPEC_V1_CONFIG: dict[str, Any] = {
    "schema_version": "WS6-fail-passive-1",
    "variant": "spec_v1",
    "description": "Verbatim pre-registered constants from ws6_protocol_and_freeze/interlock_spec.json",
    "release_period_ms": 200,
    "shift_abs_max_ms": 15.0,
    "lag_consensus_min": 2,
    "lag_support_min": 0.55,
    "slow_frame_ms": 100.0,
    "slow_fraction_max": 0.08,
    "hard_frame_age_ms": 600.0,
    "two_channel_disagreement_max_mm_s": 16.0,
    "clear_consecutive_releases": 5,
    "rest_speed_abs_max_mm_s": 1.0,
    "stable_consecutive_velocity_span_max_mm_s": 3.0,
    "cruise_min_abs_speed_mm_s": 5.0,
    "same_direction_required_for_cruise": True,
    "max_abs_gain_adjusted_inertial_dv_per_release_mm_s": 3.0,
    "allow_cruise_reanchor": False,
    "cruise_reanchor_note": (
        "Per WS6-fail-passive-1 reanchor.epoch: frozen C2/C3 rely on 6-step wheel velocity "
        "history hist[k] and elapsed-motion features; mid-cruise epoch slicing would inject "
        "synthetic zero-speed artifacts without a valid documented mid-cruise state construction, "
        "so wrapper tracks the cruise predicate diagnostically and remains latched until "
        "verified stationary rest re-anchor."
    ),
    "backlog_window_releases": 1,
    "backlog_consecutive_trips": 1,
    "backlog_check_mode": "any_nonempty_channel",
    "trip_on_no_geometric_lag_at_rest": True,
    "clock_drift_bound_ppm": 50.0,
}

# First-principles B1-only physical refinement (zero B2+B3 tuning):
# - slow_frame_ms = 200 ms (= 1 release period, matching map_lag_dv's 1-release lag buffer)
# - backlog_window_releases = 5 (1.0 s = ~100 frames/ch, matching clear_consecutive_releases)
# - hard_frame_age_ms = 350 ms (stricter than spec_v1's 600 ms, matching raw_adapter.MAX_AGE_NS)
# - trip_on_no_geometric_lag_at_rest = False (do not falsely latch on a single repeated Modbus poll
#   at verified stationary rest |v|<=1 mm/s when >=2 fresh T03 channels are live, observed on B1 O01/O09/O13)
SPEC_V1_B1_TUNED_CONFIG: dict[str, Any] = {
    **SPEC_V1_CONFIG,
    "variant": "spec_v1_b1_tuned",
    "description": (
        "First-principles physical refinement calibrated strictly on B1 (17 legs, O01-O18) "
        "with zero exposure to B2+B3 attack sets: aligns slow_frame_ms to the 1-release (200 ms) "
        "map_lag_dv causal lag buffer over a 5-release (1.0 s, ~100 frames/ch) window, tightens "
        "hard_frame_age_ms from 600 ms to 350 ms (raw_adapter.MAX_AGE_NS), and exempts single "
        "repeated-wheel-poll non-geometric lag ticks strictly at verified stationary rest with >=2 live T03 channels."
    ),
    "slow_frame_ms": 200.0,
    "backlog_window_releases": 5,
    "hard_frame_age_ms": 350.0,
    "trip_on_no_geometric_lag_at_rest": False,
}

# Canonical publication aliases for FP-Guard configurations
FP_GUARD_STRICT_CONFIG: dict[str, Any] = SPEC_V1_CONFIG
FP_GUARD_CONFIG: dict[str, Any] = SPEC_V1_B1_TUNED_CONFIG

RECEIPT_REQUIRED_FIELDS: tuple[str, ...] = (
    "pi_boot",
    "esp_boot",
    "release_index",
    "cutoff_ns",
    "compute_done_ns",
    "published_ns",
    "max_used_arrival_ns",
    "ingress_watermark_ns",
    "wheel_transaction_id",
    "shift_interval_ms",
    "lag_consensus",
    "per_channel_diag",
    "state_before",
    "reason_bits",
    "delta_C",
    "C_last",
    "physical_head_emit",
    "residual_mlp_emit",
    "state_after",
    "publication_ack",
)

V_MOVE_MIN = 3.0
T_ACTIVE_POST = 0.75
SPAN_TAU_DEFAULT = 1.0


def canonical_config_sha256(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tightest_pair(cal: dict[int, float], weights: np.ndarray) -> tuple[int, int]:
    keys = list(cal.keys())
    if len(keys) == 2:
        return keys[0], keys[1]
    best_key = None
    best_pair = (keys[0], keys[1])
    for idx_a in range(len(keys)):
        for idx_b in range(idx_a + 1, len(keys)):
            a, b = keys[idx_a], keys[idx_b]
            key = (abs(cal[a] - cal[b]), -(float(weights[a]) + float(weights[b])))
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (a, b)
    return best_pair


def _consensus(values: np.ndarray, weights: np.ndarray, gains: np.ndarray, minimum: float):
    cal = {
        c: float(values[c]) * float(gains[c])
        for c in range(3)
        if np.isfinite(values[c]) and np.isfinite(weights[c]) and float(weights[c]) >= minimum
    }
    if len(cal) < 2:
        return None
    i, j = _tightest_pair(cal, weights)
    u, v = cal[i], cal[j]
    avg = (u + v) * 0.5
    trust = 1.0 / (1.0 + ((u - v) / (5.0 + 0.25 * abs(avg))) ** 2)
    return u, v, avg, trust, min(float(weights[i]), float(weights[j]))


def _signed_agreement(d: float, u: float, v: float) -> float:
    a, b = d - u, d - v
    return float(np.sign(a) * min(abs(a), abs(b))) if a * b > 0.0 else 0.0


class IncrementalC2C3Engine:
    """Strictly causal O(1)-per-tick frozen ensemble engine for C2 and C3.

    Reproduces `models_c3.extract_features` + `audit_core.independent_head`
    bit-for-bit on any causal prefix or fresh rest-anchored epoch.
    """

    def __init__(self, model_name: str, cfgs: list[dict[str, Any]]):
        if model_name not in ("PG_WIF", "OE_WIF", "C3", "C2"):
            raise ValueError(f"Unsupported model for IncrementalWIFEngine: {model_name}")
        self.model_name = model_name
        self.cfgs = cfgs
        self.n_members = len(cfgs)
        spec0 = cfgs[0].get("spec") or dict(span_tau=float(cfgs[0].get("span_tau", 1.0)), bias_mode="none")
        gains0 = cfgs[0].get("channel_gains", [1.0, 1.0, 1.0])
        for cfg in cfgs[1:]:
            if cfg.get("channel_gains", [1.0, 1.0, 1.0]) != gains0:
                raise ValueError("Inconsistent channel_gains across frozen ensemble members")
            if (cfg.get("spec") or {}) != (cfgs[0].get("spec") or {}):
                raise ValueError("Inconsistent spec across frozen ensemble members")
        if spec0.get("closed_loop", False):
            raise ValueError("Closed-loop models not supported by feedforward frozen engine")

        self.gains = np.asarray(gains0, dtype=np.float64)
        self.spec = dict(spec0)
        self.span_tau = float(self.spec.get("span_tau", SPAN_TAU_DEFAULT))
        self.bias_mode = str(self.spec.get("bias_mode", "none"))
        self.use_bias = self.bias_mode != "none"
        self.tau_dyn = float(self.spec.get("bias_tau_dyn", 15.0))
        self.tau_cruise = float(self.spec.get("bias_tau_cruise", 0.35))
        self.quiet_hold_s = float(self.spec.get("bias_quiet_hold_s", 0.50))
        self.dyn_v = float(self.spec.get("bias_dyn_v", 7.5))
        self.dyn_r = float(self.spec.get("bias_dyn_r", 3.5))
        self.bias_v2 = bool(self.spec.get("bias_v2", False))
        self.phys_head = bool(self.spec.get("phys_head", False))
        self.phys_gate = self.phys_head and self.use_bias and bool(self.spec.get("phys_gate", False))
        self.mag_cap = float(self.spec.get("mag_cap", 2.5))
        self.d_u = 25 + (3 if self.use_bias else 0)
        self.d_e = 21 + (3 if self.use_bias else 0)

        # Pre-pack frozen numpy arrays across all ensemble members for fast O(1) inference
        self._us = np.stack([np.asarray(c["u_scale"], dtype=np.float64) for c in cfgs])
        self._em = np.stack([np.asarray(c["e_mean"], dtype=np.float64) for c in cfgs])
        self._es = np.stack([np.asarray(c["e_scale"], dtype=np.float64) for c in cfgs])
        self._Wu = np.stack([np.asarray(c["W_u"], dtype=np.float64) for c in cfgs])
        self._We = np.stack([np.asarray(c["W_e"], dtype=np.float64) for c in cfgs])
        self._bh = np.stack([np.asarray(c["b_h"], dtype=np.float64) for c in cfgs])
        self._w_mag = np.stack([np.asarray(c["w_mag"], dtype=np.float64) for c in cfgs])
        self._w_gate = np.stack([np.asarray(c["w_gate"], dtype=np.float64) for c in cfgs])
        self._b_gate = np.asarray([float(c["b_gate"]) for c in cfgs], dtype=np.float64)
        if self.phys_head:
            self._alpha_phys = np.asarray([float(c["alpha_phys"]) for c in cfgs], dtype=np.float64)
            if self.phys_gate:
                self._pg_w_snr = np.asarray([float(c["pg_w_snr"]) for c in cfgs], dtype=np.float64)
                self._pg_w_ep = np.asarray([float(c.get("pg_w_ep", 0.0)) for c in cfgs], dtype=np.float64)
                self._pg_w_tr = np.asarray([float(c["pg_w_tr"]) for c in cfgs], dtype=np.float64)
                self._pg_b = np.asarray([float(c["pg_b"]) for c in cfgs], dtype=np.float64)
        self.reset(epoch_start_global=0)

    def reset(self, epoch_start_global: int = 0) -> None:
        self.epoch_start = int(epoch_start_global)
        self.k_local = 0
        self.w_hist: list[float] = []
        self.h_hist: list[float] = []
        self.valid_hist: list[bool] = []
        self.v_hist: list[float] = []
        self.prev_hist: list[int] = []
        self.fused_hist: list[float] = []
        self.wheel_v_buf = np.zeros(6, dtype=np.float64)
        self.levels = np.zeros(2, dtype=np.float64)
        self.first_move_q: float | None = None
        self.last_move_q: float | None = None
        self.leaky = 0.0
        self.last_dyn_q = -1e9
        self.b_anc = 0.0
        self.snr_ep = 0.0
        self.anchor_broken = False
        self.prev_u13 = 0.0
        self.prev_u14 = 0.0
        self.prev_u16 = 0.0
        self.e10_ring: list[float] = []
        self.u16_ring: list[float] = []
        self.raw_C_members = np.zeros(self.n_members, dtype=np.float64)

    def _span_innovation_step(self, e_loc: int, m: int) -> tuple[float, bool]:
        if e_loc < 0:
            return 0.0, False
        chain = [e_loc]
        for _ in range(m):
            p = self.prev_hist[chain[-1]]
            if p < 0:
                return 0.0, False
            chain.append(p)
        ix = chain[::-1]
        d = np.empty(m, dtype=np.float64)
        for j in range(m):
            f_idx = ix[j + 1] + 1
            if f_idx >= len(self.fused_hist):
                return 0.0, False
            fv = self.fused_hist[f_idx]
            if not np.isfinite(fv):
                return 0.0, False
            d[j] = fv
        wheels = np.empty(m + 1, dtype=np.float64)
        dt = np.empty(m + 1, dtype=np.float64)
        for j, idx in enumerate(ix):
            wv = self.v_hist[idx]
            hv = self.h_hist[idx]
            if not (np.isfinite(wv) and np.isfinite(hv) and hv > 0.0):
                return 0.0, False
            wheels[j] = wv
            dt[j] = hv
        local = wheels - np.r_[0.0, np.cumsum(d)]
        r = float(np.average(local[1:], weights=dt[1:]) - np.average(local[:-1], weights=dt[:-1]))
        if not np.isfinite(r):
            return 0.0, False
        return r, True

    def step(self, obs_tick: dict[str, Any]) -> dict[str, Any]:
        """Advance engine by one causal release tick.

        obs_tick contains global-indexed `interval_prev`/`wheel_prev`, `lag_left`, `lag_right`,
        and scalar/length-3 arrays for `q_abs`, `w`, `h`, `map_lag_dv`, `map_lag_support`,
        `direct_dv`, `direct_valid`.
        """
        k = self.k_local
        q_k = float(obs_tick["q_abs"])
        w_k = float(obs_tick["w"])
        h_k = float(obs_tick["h"])
        prev_g = int(obs_tick.get("wheel_prev", obs_tick["interval_prev"]))
        lag_l_g = int(obs_tick["lag_left"])
        lag_r_g = int(obs_tick["lag_right"])

        prev_loc = prev_g - self.epoch_start if prev_g >= self.epoch_start else -1
        left_loc = lag_l_g - self.epoch_start if lag_l_g >= self.epoch_start else -1
        right_loc = lag_r_g - self.epoch_start if lag_r_g >= self.epoch_start else -1
        if left_loc < 0 or right_loc < 0:
            left_loc = -1
            right_loc = -1

        map_lag_dv = np.asarray(obs_tick["map_lag_dv"], dtype=np.float64)
        map_lag_sup = np.asarray(obs_tick["map_lag_support"], dtype=np.float64)
        direct_dv = np.asarray(obs_tick["direct_dv"], dtype=np.float64)
        direct_val = np.asarray(obs_tick["direct_valid"], dtype=np.float64)

        # Compute fused median for span_innovation at this tick
        samples = map_lag_dv * self.gains
        supported = np.isfinite(samples) & np.isfinite(map_lag_sup) & (map_lag_sup >= 0.55)
        if int(supported.sum()) >= 2:
            fused_k = float(np.median(samples[supported]))
        else:
            fused_k = np.nan

        valid_k = bool(k > 0 and np.isfinite(h_k) and h_k > 1e-6 and 0 <= prev_loc < k)
        if valid_k:
            dw_k = w_k - self.w_hist[prev_loc]
            v_k = dw_k / h_k
            new_buf = np.empty(6, dtype=np.float64)
            new_buf[1:] = self.wheel_v_buf[:-1]
            new_buf[0] = v_k
            self.wheel_v_buf = new_buf
        else:
            dw_k = 0.0
            v_k = np.nan

        self.w_hist.append(w_k)
        self.h_hist.append(h_k if valid_k else np.nan)
        self.valid_hist.append(valid_k)
        self.v_hist.append(v_k)
        self.prev_hist.append(prev_loc if valid_k else -1)
        self.fused_hist.append(fused_k)

        if k == 0:
            self.e10_ring.append(0.0)
            self.u16_ring.append(0.0)
            self.k_local += 1
            zeros = np.zeros(self.n_members, dtype=np.float64)
            return dict(
                inc_total_members=zeros,
                inc_mlp_members=zeros,
                inc_phys_members=zeros,
                raw_C_members=self.raw_C_members.copy(),
                inc_total_ens=0.0,
                inc_mlp_ens=0.0,
                inc_phys_ens=0.0,
                raw_C_ens=0.0,
            )

        U = np.zeros(self.d_u, dtype=np.float64)
        E = np.zeros(self.d_e, dtype=np.float64)

        v0, v1, v2, v3, v4, v5 = self.wheel_v_buf
        vmax = float(np.max(np.abs(self.wheel_v_buf)))
        ref = max(10.0, vmax)
        if valid_k and abs(v0) >= V_MOVE_MIN:
            if self.first_move_q is None:
                self.first_move_q = q_k
            self.last_move_q = q_k
        age = 10.0 if self.last_move_q is None else q_k - self.last_move_q
        active_k = 1.0 if (self.last_move_q is not None and age <= T_ACTIVE_POST) else 0.0
        dt = min(h_k, 0.5) if valid_k else 0.0
        scale_k = max(abs(dw_k), vmax * dt)

        U[:6] = self.wheel_v_buf / ref
        U[6:11] = np.array([
            v0 - v1, v1 - v2, v2 - v3,
            v0 - 0.25 * (v1 + v2 + v3 + v4),
            v1 - 0.25 * (v2 + v3 + v4 + v5),
        ], dtype=np.float64) / ref
        U[11:13] = np.tanh(self.wheel_v_buf[:2] / 80.0)
        E[0] = math.log1p(vmax / 20.0) / 3.0
        E[1:4] = np.abs(self.wheel_v_buf[:3]) / ref
        E[4:6] = np.abs(U[6:8])
        E[6] = 0.0 if self.first_move_q is None else min(q_k - self.first_move_q, 3.0) / 3.0
        E[7] = min(age, 1.0)
        E[8] = float(np.clip(dt / 0.2 - 1.0, -1.0, 2.0))
        E[9] = 1.0 if (self.first_move_q is not None and valid_k and abs(v0) < V_MOVE_MIN) else 0.0

        lag = _consensus(map_lag_dv, map_lag_sup, self.gains, 0.55)
        delay_h = float(self.h_hist[right_loc]) if (right_loc >= 0 and self.valid_hist[right_loc]) else 0.0
        r_eff = 0.0
        avg_imu = 0.0
        dvw_lag = 0.0
        if lag and left_loc >= 0 and right_loc >= 0 and self.valid_hist[left_loc] and self.valid_hist[right_loc]:
            u_c, z_c, avg_imu, trust, support = lag
            trust *= float(np.clip((support - 0.55) / 0.35, 0.0, 1.0))
            dvw_lag = float(self.v_hist[right_loc] - self.v_hist[left_loc])
            r = _signed_agreement(dvw_lag, u_c, z_c)
            r_eff = trust * r
            noise = 3.0 + 0.20 * abs(avg_imu) + 0.04 * min(abs(self.v_hist[left_loc]), abs(self.v_hist[right_loc]))
            U[13] = r_eff / ref
            U[16] = trust * math.tanh(r / (2.5 * noise))
            U[18] = trust * avg_imu / ref
            E[10] = trust
        elif valid_k:
            dvw_lag = float(v0 - v1)

        U[14] = self.prev_u13
        U[15] = self.prev_u14
        U[17] = self.prev_u16
        self.prev_u14 = self.prev_u13
        self.prev_u13 = float(U[13])
        self.prev_u16 = float(U[16])

        self.leaky = math.exp(-min(delay_h, 0.5)) * self.leaky + U[13] * ref if active_k else 0.0
        U[19] = math.tanh(self.leaky / ref)

        direct = _consensus(direct_dv, direct_val, self.gains, 1.0)
        if valid_k and direct:
            u_d, z_d, _, trust_d, _ = direct
            U[20] = trust_d * _signed_agreement(v0 - v1, u_d, z_d) / ref
            E[16] = trust_d

        self.e10_ring.append(float(E[10]))
        self.u16_ring.append(float(U[16]))
        if len(self.e10_ring) > 4:
            self.e10_ring.pop(0)
            self.u16_ring.pop(0)
        mean_trust = 0.25 * sum(self.e10_ring)
        max_snr = max(abs(x) for x in self.u16_ring)
        E[11] = mean_trust
        E[12] = abs(U[13])
        E[13] = abs(U[16])
        E[14] = max_snr
        E[15] = mean_trust * max(0.0, 1.0 - max_snr)
        env_k = min(1.0, max(float(E[10]), mean_trust) / 0.15)

        for idx_s, m_span in enumerate((2, 3)):
            r_sp, ok_sp = self._span_innovation_step(right_loc, m_span)
            r_val = r_sp if ok_sp else 0.0
            if valid_k and abs(v0) < 1.0 and abs(v1) < 1.0:
                self.levels[idx_s] = 0.0
            else:
                self.levels[idx_s] = math.exp(-delay_h / self.span_tau) * self.levels[idx_s] + r_val
            ci = 2 * idx_s
            U[21 + ci] = r_val / ref
            U[22 + ci] = self.levels[idx_s] / ref
            E[17 + ci] = abs(U[21 + ci])
            E[18 + ci] = abs(U[22 + ci])

        b_disp_k = 0.0
        ep_snr_k = 0.0
        if self.use_bias:
            dt_lag = min(delay_h, 0.5) if delay_h > 0.0 else 0.0
            dt_step = dt_lag if dt_lag > 0.0 else (dt if dt > 0.0 else 0.2)
            m_dyn = max(abs(avg_imu) / self.dyn_v, abs(dvw_lag) / self.dyn_v, abs(r_eff) / self.dyn_r)
            if m_dyn >= 1.0:
                self.last_dyn_q = q_k
            in_dyn = (q_k - self.last_dyn_q) <= self.quiet_hold_s
            still = (valid_k and abs(v0) < 1.0 and abs(v1) < 1.0) or (active_k <= 0.0)
            if self.bias_v2:
                has_pair = (left_loc >= 0 and right_loc >= 0 and self.valid_hist[left_loc] and self.valid_hist[right_loc])
                moving_pair = has_pair and (abs(self.v_hist[right_loc]) >= V_MOVE_MIN or abs(self.v_hist[left_loc]) >= V_MOVE_MIN)
                if moving_pair and (lag is None):
                    self.anchor_broken = True
                if still:
                    self.b_anc = 0.0
                    self.snr_ep = 0.0
                    self.anchor_broken = False
                elif not in_dyn:
                    dec_c = math.exp(-dt_step / self.tau_cruise)
                    self.b_anc = dec_c * self.b_anc
                    self.snr_ep = dec_c * self.snr_ep
                    if abs(self.b_anc) < 1.0:
                        self.anchor_broken = False
                elif self.anchor_broken:
                    self.b_anc = 0.0
                    self.snr_ep = 0.0
                else:
                    decay = math.exp(-dt_step / self.tau_dyn) if (self.tau_dyn > 0.0 and math.isfinite(self.tau_dyn)) else 1.0
                    self.b_anc = decay * self.b_anc + r_eff
                    self.snr_ep = max(decay * self.snr_ep, abs(float(U[16])))
                b_noise = 3.0 + 0.20 * abs(avg_imu) + 0.04 * vmax
            else:
                if still:
                    self.b_anc = 0.0
                elif in_dyn:
                    decay = math.exp(-dt_step / self.tau_dyn) if (self.tau_dyn > 0.0 and math.isfinite(self.tau_dyn)) else 1.0
                    self.b_anc = decay * self.b_anc + r_eff
                else:
                    self.b_anc = math.exp(-dt_step / self.tau_cruise) * self.b_anc
                b_noise = 3.0 + 0.04 * vmax
            b_disp_k = self.b_anc * dt_lag
            ep_snr_k = self.snr_ep
            u_b1 = self.b_anc / ref
            u_b2 = (self.b_anc * dt_lag / max(scale_k, 1.0)) if scale_k > 0.0 else 0.0
            u_b3 = math.tanh(self.b_anc / (2.5 * b_noise))
            U[25] = u_b1
            U[26] = u_b2
            U[27] = u_b3
            E[21] = abs(u_b1)
            E[22] = abs(u_b2)
            E[23] = abs(u_b3)

        # Vectorized forward pass across all 5 frozen ensemble members
        un = np.clip(U[None, :] / self._us, -6.0, 6.0)
        en = np.clip((E[None, :] - self._em) / self._es, -6.0, 6.0)
        uu = np.einsum("mi,mih->mh", un, self._Wu)
        eu = np.einsum("mi,mih->mh", en, self._We) + self._bh
        hp = np.tanh(uu + eu)
        hm = np.tanh(-uu + eu)
        odd = 0.5 * (hp - hm)
        even = 0.5 * (hp + hm)
        mag = self.mag_cap * np.tanh(np.einsum("mh,mh->m", odd, self._w_mag) / self.mag_cap)
        z = np.clip(np.einsum("mh,mh->m", even, self._w_gate) + self._b_gate, -30.0, 30.0)
        gate = (1.0 / (1.0 + np.exp(-z))) ** 2
        inc_mlp = active_k * scale_k * env_k * gate * mag
        if self.phys_head:
            if self.phys_gate:
                zg = (self._pg_w_snr * E[23] + self._pg_w_ep * ep_snr_k
                      + self._pg_w_tr * E[11] + self._pg_b)
                gphys = (1.0 / (1.0 + np.exp(-np.clip(zg, -30.0, 30.0)))) ** 2
                inc_phys = active_k * env_k * gphys * self._alpha_phys * b_disp_k
            else:
                inc_phys = active_k * env_k * gate * self._alpha_phys * b_disp_k
        else:
            inc_phys = np.zeros(self.n_members, dtype=np.float64)

        inc_mlp = np.nan_to_num(inc_mlp, nan=0.0, posinf=0.0, neginf=0.0)
        inc_phys = np.nan_to_num(inc_phys, nan=0.0, posinf=0.0, neginf=0.0)
        inc_total = inc_mlp + inc_phys
        self.raw_C_members = self.raw_C_members + inc_total
        self.k_local += 1

        return dict(
            inc_total_members=inc_total,
            inc_mlp_members=inc_mlp,
            inc_phys_members=inc_phys,
            raw_C_members=self.raw_C_members.copy(),
            inc_total_ens=float(np.mean(inc_total)),
            inc_mlp_ens=float(np.mean(inc_mlp)),
            inc_phys_ens=float(np.mean(inc_phys)),
            raw_C_ens=float(np.mean(self.raw_C_members)),
        )


class EpochPhysicsDiagnosticEngine:
    """Optional diagnostic engine wrapping frozen WS2 physics baselines (P1_with_tilt, P3_with_tilt).

    Maintains strictly causal epoch buffers and calls frozen `physics_baselines.predict_model`
    without modifying any frozen parameters. Marked diagnostic-only per WS5 verdict.
    """

    def __init__(self, model_name: str, phys_cfg: dict[str, Any]):
        from . import physics_baselines as PB
        self.PB = PB
        self.model_name = model_name
        self.cfg = phys_cfg
        self.gains = np.asarray(phys_cfg["gains"], dtype=np.float64)
        self.n_members = 1
        self.phys_head = True
        self.reset(0)

    def reset(self, epoch_start_global: int = 0) -> None:
        self.epoch_start = int(epoch_start_global)
        self.buf: dict[str, list[Any]] = {
            k: [] for k in ("q_abs", "q", "s", "h", "w", "interval_prev", "wheel_prev",
                            "lag_left", "lag_right", "I", "J", "valid",
                            "map_lag_dv", "map_lag_support", "direct_dv", "direct_valid")
        }
        self.prev_raw_C = 0.0

    def step(self, obs_tick: dict[str, Any]) -> dict[str, Any]:
        for k in ("q_abs", "q", "s", "h", "w"):
            self.buf[k].append(float(obs_tick[k]))
        for k in ("interval_prev", "wheel_prev", "lag_left", "lag_right"):
            gv = int(obs_tick.get(k, obs_tick["interval_prev"] if k == "wheel_prev" else -1))
            lv = gv - self.epoch_start if gv >= self.epoch_start else -1
            self.buf[k].append(lv)
        if self.buf["lag_left"][-1] < 0 or self.buf["lag_right"][-1] < 0:
            self.buf["lag_left"][-1] = -1
            self.buf["lag_right"][-1] = -1
        for k in ("I", "J", "map_lag_dv", "map_lag_support", "direct_dv"):
            self.buf[k].append(np.asarray(obs_tick[k], dtype=np.float64).copy())
        for k in ("valid", "direct_valid"):
            self.buf[k].append(np.asarray(obs_tick[k], dtype=bool).copy())

        x_ep = {k: np.asarray(v) for k, v in self.buf.items()}
        if len(x_ep["w"]) <= 1:
            raw_C = 0.0
        else:
            y_ep = self.PB.predict_model(self.model_name, x_ep, self.cfg)
            raw_C = float(x_ep["w"][-1] - y_ep[-1])
        inc = raw_C - self.prev_raw_C
        self.prev_raw_C = raw_C
        return dict(
            inc_total_members=np.array([inc], dtype=np.float64),
            inc_mlp_members=np.array([0.0], dtype=np.float64),
            inc_phys_members=np.array([inc], dtype=np.float64),
            raw_C_members=np.array([raw_C], dtype=np.float64),
            inc_total_ens=inc,
            inc_mlp_ens=0.0,
            inc_phys_ens=inc,
            raw_C_ens=raw_C,
        )


def build_frozen_engine(model_name: str, configs: dict[str, Any]):
    if model_name in ("PG_WIF", "OE_WIF", "C3", "C2"):
        return IncrementalC2C3Engine(model_name, configs[model_name])
    if model_name in ("CF_DZ_Tilt", "FDI_Bridge_Tilt", "P1_with_tilt", "P3_with_tilt"):
        return EpochPhysicsDiagnosticEngine(model_name, configs["PHYS"][model_name])
    raise ValueError(f"Unsupported model for interlock wrapper: {model_name}")


# Canonical publication alias
IncrementalWIFEngine = IncrementalC2C3Engine


class FailPassiveInterlockWrapper:
    """Strictly causal outer fail-passive safety interlock (FP-Guard)."""

    def __init__(
        self,
        model_name: str,
        configs: dict[str, Any],
        interlock_cfg: dict[str, Any] | None = None,
        *,
        pi_boot: str = "offline_pi_boot",
        esp_boot: str = "offline_esp_boot",
        origin_ns: int = 0,
    ):
        self.model_name = model_name
        self.configs = configs
        self.cfg = copy.deepcopy(SPEC_V1_CONFIG if interlock_cfg is None else interlock_cfg)
        self.pi_boot = str(pi_boot)
        self.esp_boot = str(esp_boot)
        self.origin_ns = int(origin_ns)
        self.period_ns = int(self.cfg["release_period_ms"]) * 1_000_000

        self.engine = build_frozen_engine(model_name, configs)
        self.gains = np.asarray(self.engine.gains, dtype=np.float64)
        self.n_members = int(self.engine.n_members)
        self.has_phys_head = bool(self.engine.phys_head)
        self.has_mlp_head = model_name in ("PG_WIF", "OE_WIF", "C3", "C2")

        self.reset()

    def reset(self) -> None:
        self.state = "PASSIVE_LATCHED"
        self.C_last = 0.0
        self.C_last_members = np.zeros(self.n_members, dtype=np.float64)
        self.w_last: float | None = None
        self.y_last: float | None = None
        self.prev_cutoff_ns: int | None = None
        self.expected_k = 0
        self.epoch_active = False
        self.prev_raw_C = 0.0
        self.prev_raw_C_members = np.zeros(self.n_members, dtype=np.float64)
        self.rest_clear_window: list[tuple[int, float, dict[str, Any]]] = []
        self.cruise_clear_window: list[tuple[int, float]] = []
        self.w_by_k: dict[int, float] = {}
        self.valid_wheel_k: set[int] = set()
        # Optional multi-release backlog history buffer (for B1-tuned variant if enabled)
        self.ch_window_history: list[list[tuple[int, int]]] = []  # list of [(fresh, slow) * 3]
        self.backlog_streak = 0
        self.engine.reset(0)

    def _evaluate_triggers(self, tick: dict[str, Any]) -> tuple[int, list[str], dict[str, Any]]:
        """Evaluate ALL WS6-fail-passive-1 triggers simultaneously (no short-circuiting)."""
        mask = 0
        reasons: list[str] = []

        def add_reason(name: str) -> None:
            nonlocal mask
            bit = REASON_BITS[name]
            if not (mask & bit):
                mask |= bit
                reasons.append(name)

        k = int(tick["release_index"])
        pi_boot = tick.get("pi_boot")
        esp_boot = tick.get("esp_boot")
        cutoff_ns = tick.get("cutoff_ns")
        watermark_ns = tick.get("ingress_watermark_ns")
        max_used_ns = tick.get("max_used_arrival_ns")

        # 1. Boot & cutoff validation
        if not pi_boot or not esp_boot or str(pi_boot) != self.pi_boot or str(esp_boot) != self.esp_boot:
            add_reason("BOOT_MISMATCH")
        if cutoff_ns is None or not isinstance(cutoff_ns, (int, np.integer)):
            add_reason("CUTOFF_INVALID")
        else:
            cutoff_ns = int(cutoff_ns)
            if self.prev_cutoff_ns is not None and cutoff_ns <= self.prev_cutoff_ns:
                add_reason("CUTOFF_INVALID")
            if k != self.expected_k:
                add_reason("CUTOFF_INVALID")

        # 2. Wheel transaction validation
        wheel = tick["wheel"]
        tx_id = int(wheel.get("transaction_id", -1))
        w_mm = wheel.get("w_mm", np.nan)
        s_s = wheel.get("s_s", np.nan)
        w_arrival_ns = wheel.get("arrival_ns")
        wheel_valid = bool(
            wheel.get("valid", True)
            and tx_id >= 0
            and w_mm is not None and np.isfinite(w_mm)
            and s_s is not None and np.isfinite(s_s)
            and (w_arrival_ns is None or cutoff_ns is None or int(w_arrival_ns) <= int(cutoff_ns))
        )
        if not wheel_valid:
            add_reason("WHEEL_INVALID")

        # 3. Ingress watermark & causal arrival bound
        if (watermark_ns is None or cutoff_ns is None
                or int(watermark_ns) < int(cutoff_ns)
                or (max_used_ns is not None and int(max_used_ns) > int(cutoff_ns))):
            add_reason("INGRESS_WATERMARK_UNAVAILABLE")

        # 4. Clock shift envelope [-shift_abs_max_ms, +shift_abs_max_ms] inclusive
        clock = tick.get("clock") or {}
        shift_int = clock.get("shift_interval_ms")
        shift_limit = float(self.cfg["shift_abs_max_ms"])
        clock_bad = (
            bool(clock.get("unknown_mapping", False))
            or bool(clock.get("unbounded_drift", False))
            or bool(clock.get("stale_sync", False))
            or bool(clock.get("boot_changed", False))
            or shift_int is None
            or len(shift_int) != 2
            or not (np.isfinite(shift_int[0]) and np.isfinite(shift_int[1]))
            or float(shift_int[0]) > float(shift_int[1])
            or float(shift_int[0]) < -shift_limit
            or float(shift_int[1]) > shift_limit
        )
        if clock_bad:
            add_reason("CLOCK_SHIFT")

        # 5. Per-channel raw ingress gap & backlog in (prev_cutoff, cutoff]
        ch_win = tick.get("channel_window")
        slow_frac_max = float(self.cfg["slow_fraction_max"])
        hard_age_max = float(self.cfg["hard_frame_age_ms"])
        lag_min = int(self.cfg["lag_consensus_min"])
        win_releases = max(1, int(self.cfg.get("backlog_window_releases", 1)))
        consec_trips_req = max(1, int(self.cfg.get("backlog_consecutive_trips", 1)))
        backlog_mode = str(self.cfg.get("backlog_check_mode", "any_nonempty_channel"))

        per_ch_diag: dict[str, Any] = {}
        fresh_channels = 0
        any_seq_hole = False
        any_unknown_timing = False
        any_hard_age = False
        slow_channels_this_tick = 0
        curr_counts: list[tuple[int, int]] = []

        if ch_win is None or len(ch_win) != 3:
            add_reason("GAP_FRESH_CHANNELS")
            add_reason("BACKLOG_UNKNOWN_TIMING")
            for ch in range(3):
                per_ch_diag[f"ch{ch}"] = dict(
                    fresh_count=0, slow_count=0, slow_fraction=None,
                    max_age_ms=None, gap_flag=True, seq_hole_flag=True,
                )
            curr_counts = [(0, 0), (0, 0), (0, 0)]
        else:
            for ch in range(3):
                c = ch_win[ch]
                fc = int(c.get("fresh_count", 0))
                sc = int(c.get("slow_count", 0))
                ma = c.get("max_age_ms")
                ma_f = None if (ma is None or not np.isfinite(ma)) else float(ma)
                unk = bool(c.get("unknown_timing_or_id", False))
                hole = bool(c.get("seq_hole_in_support", False))
                gap_flag = fc <= 0
                if fc > 0:
                    fresh_channels += 1
                if unk:
                    any_unknown_timing = True
                if hole:
                    any_seq_hole = True
                if ma_f is not None and ma_f > hard_age_max:
                    any_hard_age = True
                sf = (float(sc) / float(fc)) if fc > 0 else None
                curr_counts.append((fc, sc))
                per_ch_diag[f"ch{ch}"] = dict(
                    fresh_count=fc,
                    slow_count=sc,
                    slow_fraction=sf,
                    max_age_ms=ma_f,
                    gap_flag=gap_flag,
                    seq_hole_flag=hole,
                    unknown_timing_or_id=unk,
                )

        # Rolling window slow fraction calculation (1 release = exact WS6 spec_v1)
        self.ch_window_history.append(curr_counts)
        if len(self.ch_window_history) > win_releases:
            self.ch_window_history.pop(0)
        nonempty_slow_channels = 0
        nonempty_channels_win = 0
        for ch in range(3):
            tot_f = sum(w[ch][0] for w in self.ch_window_history)
            tot_s = sum(w[ch][1] for w in self.ch_window_history)
            win_sf = (float(tot_s) / float(tot_f)) if tot_f > 0 else None
            per_ch_diag[f"ch{ch}"]["window_slow_fraction"] = win_sf
            if tot_f > 0:
                nonempty_channels_win += 1
                if win_sf is not None and win_sf > slow_frac_max:
                    nonempty_slow_channels += 1

        if backlog_mode == "any_nonempty_channel":
            backlog_exceeded = nonempty_slow_channels >= 1
        elif backlog_mode == "healthy_quorum_broken":
            # Fewer than lag_consensus_min channels remain under slow_fraction_max
            healthy_ch = nonempty_channels_win - nonempty_slow_channels
            backlog_exceeded = healthy_ch < lag_min
        else:
            raise ValueError(f"Unknown backlog_check_mode: {backlog_mode}")

        if backlog_exceeded:
            self.backlog_streak += 1
        else:
            self.backlog_streak = 0

        if fresh_channels < lag_min:
            add_reason("GAP_FRESH_CHANNELS")
        if any_seq_hole:
            add_reason("GAP_SEQ_HOLE")
        if any_unknown_timing:
            add_reason("BACKLOG_UNKNOWN_TIMING")
        if any_hard_age:
            add_reason("BACKLOG_HARD_AGE")
        if self.backlog_streak >= consec_trips_req:
            add_reason("BACKLOG_SLOW_FRACTION")

        # 6. Lag consensus & two-channel disagreement (lag branch and direct branch)
        obs = tick["obs_tick"]
        lag_l = int(obs["lag_left"])
        lag_r = int(obs["lag_right"])
        lag_dv = np.asarray(obs["map_lag_dv"], dtype=np.float64)
        lag_sup = np.asarray(obs["map_lag_support"], dtype=np.float64)
        dir_dv = np.asarray(obs["direct_dv"], dtype=np.float64)
        dir_val = np.asarray(obs["direct_valid"], dtype=bool)
        lag_sup_min = float(self.cfg["lag_support_min"])
        dis_max = float(self.cfg["two_channel_disagreement_max_mm_s"])

        lag_geom_ok = (lag_l >= 0 and lag_r >= 0 and lag_l < lag_r < k)
        lag_eligible_chs: list[int] = []
        if lag_geom_ok:
            for ch in range(3):
                if np.isfinite(lag_dv[ch]) and np.isfinite(lag_sup[ch]) and float(lag_sup[ch]) >= lag_sup_min:
                    lag_eligible_chs.append(ch)
        lag_consensus = len(lag_eligible_chs)

        for ch in range(3):
            per_ch_diag[f"ch{ch}"]["lag_eligible"] = ch in lag_eligible_chs
            per_ch_diag[f"ch{ch}"]["direct_valid"] = bool(dir_val[ch] and np.isfinite(dir_dv[ch]))

        trip_no_geom_rest = bool(self.cfg.get("trip_on_no_geometric_lag_at_rest", True))
        if lag_consensus < lag_min:
            # Check optional B1-physical refinement: if geometric lag is absent solely because of a
            # single repeated wheel poll at verified stationary rest (and fresh T03 channels >= 2),
            # only bypass when explicitly configured (NEVER in verbatim spec_v1!).
            if (not trip_no_geom_rest) and (not lag_geom_ok) and k >= 3 and (fresh_channels >= lag_min):
                # Only allow when previous speed was verified rest
                last_v = self._recent_wheel_speed_abs(obs)
                if last_v is None or last_v > float(self.cfg["rest_speed_abs_max_mm_s"]):
                    add_reason("LAG_CONSENSUS_LOW")
            else:
                add_reason("LAG_CONSENSUS_LOW")

        lag_two_ch_dis: float | None = None
        if lag_consensus == 2:
            i, j = lag_eligible_chs[0], lag_eligible_chs[1]
            lag_two_ch_dis = abs(float(lag_dv[i]) * float(self.gains[i]) - float(lag_dv[j]) * float(self.gains[j]))
            if not np.isfinite(lag_two_ch_dis) or lag_two_ch_dis > dis_max:
                add_reason("TWO_CH_DISAGREE_LAG")

        dir_valid_chs = [ch for ch in range(3) if bool(dir_val[ch]) and np.isfinite(dir_dv[ch])]
        dir_two_ch_dis: float | None = None
        if len(dir_valid_chs) == 2:
            i, j = dir_valid_chs[0], dir_valid_chs[1]
            prev_k = int(obs.get("wheel_prev", obs["interval_prev"]))
            if prev_k < 0 or prev_k >= k:
                add_reason("TWO_CH_DISAGREE_DIRECT")
            else:
                dir_two_ch_dis = abs(float(dir_dv[i]) * float(self.gains[i]) - float(dir_dv[j]) * float(self.gains[j]))
                if not np.isfinite(dir_two_ch_dis) or dir_two_ch_dis > dis_max:
                    add_reason("TWO_CH_DISAGREE_DIRECT")

        per_ch_diag["lag_two_ch_disagreement_mm_s"] = lag_two_ch_dis
        per_ch_diag["direct_two_ch_disagreement_mm_s"] = dir_two_ch_dis
        per_ch_diag["fresh_channels"] = fresh_channels
        per_ch_diag["backlog_streak"] = self.backlog_streak

        diag = dict(
            lag_consensus=lag_consensus,
            lag_eligible_chs=lag_eligible_chs,
            per_channel_diag=per_ch_diag,
            wheel_valid=wheel_valid,
            fresh_channels=fresh_channels,
        )
        return mask, reasons, diag

    def _recent_wheel_speed_abs(self, obs: dict[str, Any]) -> float | None:
        h_k = float(obs["h"])
        prev_k = int(obs.get("wheel_prev", obs["interval_prev"]))
        w_k = float(obs["w"])
        if np.isfinite(h_k) and h_k > 1e-6 and prev_k in self.w_by_k:
            return abs((w_k - self.w_by_k[prev_k]) / h_k)
        return None

    def step(self, tick: dict[str, Any]) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Execute one strictly causal release tick.

        Returns:
            (y_k_ens, y_k_members, receipt_dict)
        """
        k = int(tick["release_index"])
        state_before = self.state
        cutoff_ns = tick.get("cutoff_ns")
        watermark_ns = tick.get("ingress_watermark_ns")
        max_used_ns = tick.get("max_used_arrival_ns")
        wheel = tick["wheel"]
        tx_id = int(wheel.get("transaction_id", -1))
        w_k = float(wheel.get("w_mm", np.nan))
        obs_tick = tick["obs_tick"]
        clock = tick.get("clock") or {}
        shift_int = clock.get("shift_interval_ms")
        shift_rec = (
            [float(shift_int[0]), float(shift_int[1])]
            if (shift_int is not None and len(shift_int) == 2 and np.isfinite(shift_int[0]) and np.isfinite(shift_int[1]))
            else None
        )

        reason_mask, reason_list, diag = self._evaluate_triggers(tick)
        tripped = reason_mask != 0

        if diag["wheel_valid"]:
            self.w_by_k[k] = w_k
            self.valid_wheel_k.add(k)

        delta_C = 0.0
        delta_C_members = np.zeros(self.n_members, dtype=np.float64)
        phys_emit = False
        mlp_emit = False
        voting = False
        cruise_predicate_met = False

        if reason_mask & REASON_BITS["WHEEL_INVALID"]:
            # Do not synthesize position; publish explicit invalid/no-new-estimate record & latch passive
            self.state = "PASSIVE_LATCHED"
            self.epoch_active = False
            self.rest_clear_window.clear()
            self.cruise_clear_window.clear()
            y_k = float("nan")
            y_members = np.full(self.n_members, np.nan, dtype=np.float64)
        elif tripped:
            self.state = "PASSIVE_LATCHED"
            self.epoch_active = False
            self.rest_clear_window.clear()
            self.cruise_clear_window.clear()
            # Zero-jump passive emission: C_k = C_last, y_k = w_k - C_last = y_last + (w_k - w_last)
            y_k = w_k - self.C_last
            y_members = w_k - self.C_last_members
        else:
            if state_before in ("ACTIVE", "ARMED_AT_ANCHOR"):
                eng_out = self.engine.step(obs_tick)
                raw_C_k = eng_out["raw_C_ens"]
                raw_C_m = eng_out["raw_C_members"]
                delta_C = raw_C_k - self.prev_raw_C
                delta_C_members = raw_C_m - self.prev_raw_C_members
                self.prev_raw_C = raw_C_k
                self.prev_raw_C_members = raw_C_m
                self.C_last = self.C_last + delta_C
                self.C_last_members = self.C_last_members + delta_C_members
                y_k = w_k - self.C_last
                y_members = w_k - self.C_last_members
                self.state = "ACTIVE"
                phys_emit = self.has_phys_head
                mlp_emit = self.has_mlp_head
                voting = True
            else:
                # state_before == "PASSIVE_LATCHED": evaluate re-anchor predicate
                h_k = float(wheel.get("h_s", obs_tick["h"]))
                prev_k = int(wheel.get("interval_prev", obs_tick["interval_prev"]))
                new_obs = bool(wheel.get("new_obs", True))
                fresh_wheel = (
                    new_obs
                    and np.isfinite(h_k) and h_k > 1e-6
                    and prev_k >= 0 and prev_k < k and prev_k in self.w_by_k
                )
                lag_dv = np.asarray(obs_tick["map_lag_dv"], dtype=np.float64)
                inertial_bound = float(self.cfg["max_abs_gain_adjusted_inertial_dv_per_release_mm_s"])
                lag_chs = diag["lag_eligible_chs"]
                inertial_ok = (
                    len(lag_chs) >= int(self.cfg["lag_consensus_min"])
                    and all(abs(float(lag_dv[c]) * float(self.gains[c])) <= inertial_bound for c in lag_chs)
                )

                if not (fresh_wheel and inertial_ok):
                    self.rest_clear_window.clear()
                    self.cruise_clear_window.clear()
                else:
                    v_k = (w_k - self.w_by_k[prev_k]) / h_k
                    rest_max = float(self.cfg["rest_speed_abs_max_mm_s"])
                    cruise_min = float(self.cfg["cruise_min_abs_speed_mm_s"])
                    span_max = float(self.cfg["stable_consecutive_velocity_span_max_mm_s"])
                    same_dir = bool(self.cfg["same_direction_required_for_cruise"])
                    req_n = int(self.cfg["clear_consecutive_releases"])

                    # Rest predicate
                    if abs(v_k) <= rest_max:
                        if self.rest_clear_window and self.rest_clear_window[-1][0] != k - 1:
                            self.rest_clear_window.clear()
                        self.rest_clear_window.append((k, v_k, copy.deepcopy(obs_tick)))
                        if len(self.rest_clear_window) > req_n:
                            self.rest_clear_window.pop(0)
                    else:
                        self.rest_clear_window.clear()

                    # Cruise predicate (tracked per WS6 spec)
                    if abs(v_k) >= cruise_min:
                        ok_cont = True
                        if self.cruise_clear_window:
                            prev_ck, prev_cv = self.cruise_clear_window[-1]
                            if prev_ck != k - 1:
                                ok_cont = False
                            if same_dir and (v_k * prev_cv <= 0.0):
                                ok_cont = False
                        if not ok_cont:
                            self.cruise_clear_window = [(k, v_k)]
                        else:
                            self.cruise_clear_window.append((k, v_k))
                            if len(self.cruise_clear_window) > req_n:
                                self.cruise_clear_window.pop(0)
                        vs = [cv for _, cv in self.cruise_clear_window]
                        if (max(vs) - min(vs)) > span_max:
                            self.cruise_clear_window.clear()
                    else:
                        self.cruise_clear_window.clear()

                    if len(self.rest_clear_window) >= req_n:
                        # Establish fresh causal epoch from the verified clear stationary window
                        epoch_start = self.rest_clear_window[0][0]
                        self.engine.reset(epoch_start_global=epoch_start)
                        eng_out = None
                        for _, _, ep_obs in self.rest_clear_window:
                            eng_out = self.engine.step(ep_obs)
                        self.prev_raw_C = float(eng_out["raw_C_ens"])
                        self.prev_raw_C_members = eng_out["raw_C_members"].copy()
                        self.epoch_active = True
                        # Anchor release remains passive (DeltaC = 0), transitioning to ARMED_AT_ANCHOR
                        self.state = "ARMED_AT_ANCHOR"
                        self.rest_clear_window.clear()
                        self.cruise_clear_window.clear()
                    elif len(self.cruise_clear_window) >= req_n:
                        cruise_predicate_met = True
                        # Per WS6-fail-passive-1 reanchor.epoch line 112: remain latched mid-cruise
                        self.state = "PASSIVE_LATCHED"

                # Passive output on PASSIVE_LATCHED and on ARMED_AT_ANCHOR anchor release
                y_k = w_k - self.C_last
                y_members = w_k - self.C_last_members

        if diag["wheel_valid"]:
            self.w_last = w_k
            self.y_last = y_k
        if cutoff_ns is not None and isinstance(cutoff_ns, (int, np.integer)):
            self.prev_cutoff_ns = int(cutoff_ns)
        self.expected_k = k + 1

        receipt_timing = tick.get("receipt_timing") or {}
        compute_done_ns = receipt_timing.get("compute_done_ns", None)
        published_ns = receipt_timing.get("published_ns", None)
        publication_ack = receipt_timing.get("publication_ack", None)

        per_ch_diag = diag["per_channel_diag"]
        per_ch_diag["cruise_anchor_predicate_met"] = cruise_predicate_met
        per_ch_diag["voting"] = voting
        per_ch_diag["reason_mask"] = int(reason_mask)

        # Full 20-field WS6 online publication receipt
        receipt: dict[str, Any] = {
            "pi_boot": str(tick.get("pi_boot", "")),
            "esp_boot": str(tick.get("esp_boot", "")),
            "release_index": k,
            "cutoff_ns": None if cutoff_ns is None else int(cutoff_ns),
            "compute_done_ns": compute_done_ns,
            "published_ns": published_ns,
            "max_used_arrival_ns": None if max_used_ns is None else int(max_used_ns),
            "ingress_watermark_ns": None if watermark_ns is None else int(watermark_ns),
            "wheel_transaction_id": tx_id,
            "shift_interval_ms": shift_rec,
            "lag_consensus": int(diag["lag_consensus"]),
            "per_channel_diag": per_ch_diag,
            "state_before": state_before,
            "reason_bits": reason_list,
            "delta_C": float(delta_C),
            "C_last": float(self.C_last),
            "physical_head_emit": bool(phys_emit),
            "residual_mlp_emit": bool(mlp_emit),
            "state_after": self.state,
            "publication_ack": publication_ack,
        }
        return float(y_k), y_members, receipt


def attach_live_publication_receipt(
    receipt: dict[str, Any],
    *,
    expected_pi_boot: str,
    expected_esp_boot: str,
    expected_cutoff_ns: int,
    next_cutoff_ns: int,
    pi_boot: str,
    compute_done_ns: int,
    published_ns: int,
    publication_ack: bool,
) -> dict[str, Any]:
    """Attach externally measured same-Pi-boot compute/publication timestamps with hard WS6 checks."""
    if pi_boot != expected_pi_boot or receipt["pi_boot"] != expected_pi_boot:
        raise ValueError("Live receipt pi_boot mismatch (cross-boot rejected)")
    if receipt["esp_boot"] != expected_esp_boot:
        raise ValueError("Live receipt esp_boot mismatch (cross-boot rejected)")
    if publication_ack is not True:
        raise ValueError("Publication acknowledgment missing or False")
    if type(compute_done_ns) is not int or type(published_ns) is not int:
        raise ValueError("compute_done_ns and published_ns must be exact integer Pi monotonic ns")
    cutoff = receipt["cutoff_ns"]
    max_used = receipt["max_used_arrival_ns"]
    watermark = receipt["ingress_watermark_ns"]
    if cutoff != int(expected_cutoff_ns):
        raise ValueError("Receipt cutoff_ns does not match scheduled release cutoff")
    if max_used is None or max_used > cutoff:
        raise ValueError("Evidence arrival exceeds cutoff_ns (causality breach)")
    if watermark is None or watermark < cutoff:
        raise ValueError("Ingress watermark below cutoff_ns")
    if not (cutoff <= compute_done_ns <= published_ns <= int(next_cutoff_ns)):
        raise ValueError("Timing order violation: require cutoff <= compute_done <= published <= next_cutoff")
    out = copy.deepcopy(receipt)
    out["compute_done_ns"] = compute_done_ns
    out["published_ns"] = published_ns
    out["publication_ack"] = True
    return out


def validate_receipt_sequence(
    receipts: list[dict[str, Any]],
    *,
    expected_pi_boot: str,
    expected_esp_boot: str,
    origin_ns: int,
    first_ns: int = 1_600_000_000,
    period_ns: int = 200_000_000,
    require_live_timestamps: bool = False,
) -> dict[str, Any]:
    """Validate structural completeness and WS6 ordering/boot invariants across a leg's receipts."""
    violations: list[str] = []
    latencies_compute_ms: list[float] = []
    latencies_publish_ms: list[float] = []
    late_count = 0
    missing_count = 0

    for idx, r in enumerate(receipts):
        missing_fields = [f for f in RECEIPT_REQUIRED_FIELDS if f not in r]
        if missing_fields:
            violations.append(f"k={idx}: missing fields {missing_fields}")
            continue
        if r["release_index"] != idx:
            violations.append(f"k={idx}: release_index={r['release_index']} out of order")
            missing_count += 1
        if r["pi_boot"] != expected_pi_boot or r["esp_boot"] != expected_esp_boot:
            violations.append(f"k={idx}: boot mismatch")
        exp_cut = origin_ns + first_ns + idx * period_ns
        if r["cutoff_ns"] != exp_cut:
            violations.append(f"k={idx}: cutoff_ns={r['cutoff_ns']} != {exp_cut}")
        if r["max_used_arrival_ns"] is not None and r["cutoff_ns"] is not None:
            if r["max_used_arrival_ns"] > r["cutoff_ns"]:
                violations.append(f"k={idx}: max_used_arrival_ns > cutoff_ns")
        if r["ingress_watermark_ns"] is None or (r["cutoff_ns"] is not None and r["ingress_watermark_ns"] < r["cutoff_ns"]):
            violations.append(f"k={idx}: ingress_watermark_ns < cutoff_ns")

        # Hard passive-emission consistency check
        if r["state_after"] != "ACTIVE":
            if r["delta_C"] != 0.0 or r["physical_head_emit"] or r["residual_mlp_emit"]:
                violations.append(f"k={idx}: non-passive emission in state_after={r['state_after']}")
        if r["reason_bits"]:
            if r["state_after"] != "PASSIVE_LATCHED" or r["delta_C"] != 0.0 or r["physical_head_emit"] or r["residual_mlp_emit"]:
                violations.append(f"k={idx}: tripped release emitted or failed to latch")

        cd, pb, ack = r["compute_done_ns"], r["published_ns"], r["publication_ack"]
        if require_live_timestamps:
            next_cut = exp_cut + period_ns
            if ack is not True or type(cd) is not int or type(pb) is not int:
                violations.append(f"k={idx}: missing live receipt timestamps or ack")
                missing_count += 1
            else:
                if not (exp_cut <= cd <= pb <= next_cut):
                    violations.append(f"k={idx}: live timestamp order/deadline breach")
                    if pb > next_cut:
                        late_count += 1
                latencies_compute_ms.append((cd - exp_cut) * 1e-6)
                latencies_publish_ms.append((pb - exp_cut) * 1e-6)
        else:
            if cd is not None or pb is not None or ack is not None:
                violations.append(f"k={idx}: offline replay must keep compute_done_ns/published_ns/publication_ack null")

    return dict(
        passed=len(violations) == 0,
        n_releases=len(receipts),
        require_live_timestamps=require_live_timestamps,
        late_count=late_count,
        missing_count=missing_count,
        violation_count=len(violations),
        violations=violations[:20],
        compute_latency_ms=(
            dict(p50=float(np.quantile(latencies_compute_ms, 0.5)),
                 p95=float(np.quantile(latencies_compute_ms, 0.95)),
                 max=float(np.max(latencies_compute_ms)))
            if latencies_compute_ms else None
        ),
        publish_latency_ms=(
            dict(p50=float(np.quantile(latencies_publish_ms, 0.5)),
                 p95=float(np.quantile(latencies_publish_ms, 0.95)),
                 max=float(np.max(latencies_publish_ms)))
            if latencies_publish_ms else None
        ),
    )


def build_channel_windows_from_bank(
    q_abs: np.ndarray,
    bank: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
    *,
    cal_lag_ms: tuple[float, float, float] = (20.0, 20.0, 20.0),
    probe_unc_half_ms: float = 0.0,
    slow_frame_ms: float = 100.0,
    origin_ns: int = 0,
    period_s: float = 0.2,
    degraded_indices_by_ch: dict[int, set[int]] | None = None,
    blackout_all_indices: set[int] | None = None,
    seq_hole_indices_by_ch: dict[int, set[int]] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[int]]:
    """Build per-release causal (prev_cutoff, cutoff] T03 window diagnostics from an (m, u, a) bank.

    `m` is lag-compensated mapped source time; `m_read = m + cal_lag_s`; conservative lower bound
    of mapped board-read time is `m_read - probe_unc_half_s`, so conservative frame age is
    `u - (m_read - probe_unc_half_s) = (u - m_read) + probe_unc_half_s`.
    """
    n = len(q_abs)
    degraded_indices_by_ch = degraded_indices_by_ch or {}
    blackout_all_indices = blackout_all_indices or set()
    seq_hole_indices_by_ch = seq_hole_indices_by_ch or {}
    unc_s = float(probe_unc_half_ms) * 0.001

    prepped = []
    for ch in range(3):
        m, u, _ = bank[ch]
        m = np.asarray(m, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        m_read_lo = m + float(cal_lag_ms[ch]) * 0.001 - unc_s
        prepped.append((m_read_lo, u))

    windows: list[list[dict[str, Any]]] = []
    max_arr_ns: list[int] = []
    for k in range(n):
        cut = float(q_abs[k])
        prev_cut = float(q_abs[k - 1]) if k > 0 else float(q_abs[0] - period_s)
        ch_list: list[dict[str, Any]] = []
        k_max_u = -np.inf
        for ch in range(3):
            m_read_lo, u = prepped[ch]
            hole = k in seq_hole_indices_by_ch.get(ch, set())
            if (k in blackout_all_indices) or (k in degraded_indices_by_ch.get(ch, set())) or len(u) == 0:
                ch_list.append(dict(
                    fresh_count=0,
                    slow_count=0,
                    max_age_ms=None,
                    unknown_timing_or_id=False,
                    seq_hole_in_support=hole,
                ))
                continue
            hi_idx = int(np.searchsorted(u, cut, side="right"))
            lo_idx = int(np.searchsorted(u, prev_cut, side="right"))
            if hi_idx > 0:
                k_max_u = max(k_max_u, float(u[hi_idx - 1]))
            fc = hi_idx - lo_idx
            if fc > 0:
                ages_ms = (u[lo_idx:hi_idx] - m_read_lo[lo_idx:hi_idx]) * 1000.0
                sc = int(np.sum(ages_ms > slow_frame_ms))
                ma = float(np.max(ages_ms))
            else:
                sc = 0
                ma = None
            ch_list.append(dict(
                fresh_count=fc,
                slow_count=sc,
                max_age_ms=ma,
                unknown_timing_or_id=False,
                seq_hole_in_support=hole,
            ))
        windows.append(ch_list)
        if np.isfinite(k_max_u):
            max_arr_ns.append(origin_ns + int(round(k_max_u * 1e9)))
        else:
            max_arr_ns.append(origin_ns)
    return windows, max_arr_ns


def build_clean_synthetic_channel_windows(
    n: int,
    q_abs: np.ndarray,
    *,
    channels: tuple[int, ...] = (0, 1, 2),
    origin_ns: int = 0,
    blackout_all_indices: set[int] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[int]]:
    """Clean nominal T03 windows for analytical synthetic trajectories (e.g., 48 two-stage tracks)."""
    blackout_all_indices = blackout_all_indices or set()
    windows = []
    max_arr_ns = []
    for k in range(n):
        ch_list = []
        for ch in range(3):
            if ch in channels and k not in blackout_all_indices:
                ch_list.append(dict(
                    fresh_count=20,
                    slow_count=0,
                    max_age_ms=25.0,
                    unknown_timing_or_id=False,
                    seq_hole_in_support=False,
                ))
            else:
                ch_list.append(dict(
                    fresh_count=0,
                    slow_count=0,
                    max_age_ms=None,
                    unknown_timing_or_id=False,
                    seq_hole_in_support=False,
                ))
        windows.append(ch_list)
        max_arr_ns.append(origin_ns + int(round((float(q_abs[k]) - 0.01) * 1e9)))
    return windows, max_arr_ns


def run_offline_replay_with_interlock(
    model_name: str,
    x: dict[str, Any],
    configs: dict[str, Any],
    interlock_cfg: dict[str, Any] | None = None,
    *,
    channel_windows: list[list[dict[str, Any]]] | None = None,
    max_arrival_ns_list: list[int] | None = None,
    timing: dict[str, Any] | None = None,
    shift_interval_ms: tuple[float, float] | list[tuple[float, float] | None] = (0.0, 0.0),
    pi_boot: str = "offline_pi_boot",
    esp_boot: str = "offline_esp_boot",
    origin_ns: int = 0,
    collect_receipts: bool = True,
) -> dict[str, Any]:
    """Run any aligned observation dictionary `x` strictly tick-by-tick through the outer interlock."""
    q_abs = np.asarray(x["q_abs"], dtype=np.float64)
    n = len(q_abs)
    wrapper = FailPassiveInterlockWrapper(
        model_name, configs, interlock_cfg,
        pi_boot=pi_boot, esp_boot=esp_boot, origin_ns=origin_ns,
    )
    if channel_windows is None or max_arrival_ns_list is None:
        channel_windows, max_arrival_ns_list = build_clean_synthetic_channel_windows(
            n, q_abs, origin_ns=origin_ns
        )

    y_ens = np.empty(n, dtype=np.float64)
    y_members = np.empty((wrapper.n_members, n), dtype=np.float64)
    receipts: list[dict[str, Any]] = []
    states_after: list[str] = []
    tripped_flags = np.zeros(n, dtype=bool)
    delta_c_arr = np.zeros(n, dtype=np.float64)
    reason_lists: list[list[str]] = []

    obs_ids = timing["observation_id"] if (timing is not None and "observation_id" in timing) else None
    new_obs_arr = timing["new_obs"] if (timing is not None and "new_obs" in timing) else None
    enc_arr_s = timing["arrival"] if (timing is not None and "arrival" in timing) else None

    per_tick_shift = isinstance(shift_interval_ms, list)
    period_ns = int(wrapper.cfg["release_period_ms"]) * 1_000_000
    first_ns = int(round(float(q_abs[0]) * 1e9))

    for k in range(n):
        cutoff_ns = origin_ns + first_ns + k * period_ns
        tx_id = int(obs_ids[k]) if obs_ids is not None else (k + 1)
        new_obs = bool(new_obs_arr[k]) if new_obs_arr is not None else (
            k == 0 or (np.isfinite(x["h"][k]) and float(x["h"][k]) > 1e-6)
        )
        w_arr_ns = (
            origin_ns + int(round(float(enc_arr_s[k]) * 1e9))
            if (enc_arr_s is not None and np.isfinite(enc_arr_s[k]))
            else min(cutoff_ns, max_arrival_ns_list[k])
        )
        max_used = max(int(max_arrival_ns_list[k]), int(w_arr_ns))
        if max_used > cutoff_ns:
            max_used = cutoff_ns

        obs_tick = {
            "q_abs": float(q_abs[k]),
            "q": float(x["q"][k]),
            "s": float(x["s"][k]),
            "h": float(x["h"][k]),
            "w": float(x["w"][k]),
            "interval_prev": int(x["interval_prev"][k]),
            "wheel_prev": int(x["wheel_prev"][k]),
            "lag_left": int(x["lag_left"][k]),
            "lag_right": int(x["lag_right"][k]),
            "I": x["I"][k],
            "J": x["J"][k],
            "valid": x["valid"][k],
            "map_lag_dv": x["map_lag_dv"][k],
            "map_lag_support": x["map_lag_support"][k],
            "direct_dv": x["direct_dv"][k],
            "direct_valid": x["direct_valid"][k],
        }
        sh = shift_interval_ms[k] if per_tick_shift else shift_interval_ms
        tick = {
            "release_index": k,
            "pi_boot": pi_boot,
            "esp_boot": esp_boot,
            "cutoff_ns": cutoff_ns,
            "ingress_watermark_ns": cutoff_ns,
            "max_used_arrival_ns": max_used,
            "wheel": {
                "transaction_id": tx_id,
                "valid": tx_id >= 0 and np.isfinite(x["w"][k]) and np.isfinite(x["s"][k]),
                "new_obs": new_obs,
                "w_mm": float(x["w"][k]),
                "s_s": float(x["s"][k]),
                "h_s": float(x["h"][k]),
                "interval_prev": int(x["interval_prev"][k]),
                "arrival_ns": w_arr_ns,
            },
            "obs_tick": obs_tick,
            "channel_window": channel_windows[k],
            "clock": {
                "shift_interval_ms": sh,
                "unknown_mapping": sh is None,
                "unbounded_drift": False,
                "stale_sync": False,
                "boot_changed": False,
            },
            "receipt_timing": {
                "compute_done_ns": None,
                "published_ns": None,
                "publication_ack": None,
            },
        }
        yk, ym, rec = wrapper.step(tick)
        y_ens[k] = yk
        y_members[:, k] = ym
        states_after.append(rec["state_after"])
        tripped_flags[k] = len(rec["reason_bits"]) > 0
        delta_c_arr[k] = rec["delta_C"]
        reason_lists.append(rec["reason_bits"])
        if collect_receipts:
            receipts.append(rec)

    return dict(
        y=y_ens,
        y_members=y_members,
        states_after=states_after,
        tripped=tripped_flags,
        delta_C=delta_c_arr,
        reasons=reason_lists,
        receipts=receipts,
        latch_fraction_all=float(np.mean([s != "ACTIVE" for s in states_after])),
    )


class CausalWireMonitor:
    """Strictly causal wire.jsonl T03 arrival, backlog, and sequence-hole monitor for WS4 RawRun."""

    def __init__(self, run, *, probe: dict[str, Any], cal_lag_ms: tuple[float, float, float], slow_frame_ms: float = 100.0):
        from . import raw_adapter as RA
        self.run = run
        self.probe = probe
        self.cal_lag_ms = cal_lag_ms
        self.slow_frame_ms = float(slow_frame_ms)
        self.unc_ns = int(round(float(probe["uncertainty_half_ms"]) * 1_000_000.0))
        self.offset_ns = float(probe["offset_esp_minus_pc_ns"])
        self._wf = (run.imu / "wire.jsonl").open("rb")
        self._source = RA.Envelopes(self._wf, "pc_monotonic_ns")
        self._frag = bytearray()
        self._nonce = None
        self._seen: dict[int, Any] = {}
        self.prev_source_seq: dict[int, int] = {}
        self.prev_m_read_s: dict[int, float] = {}
        self.seq_holes: dict[int, list[tuple[float, float]]] = {0: [], 1: [], 2: []}
        self.last_arr_ns = [run.origin_ns, run.origin_ns, run.origin_ns]
        self.frames_in_window: list[list[tuple[int, float]]] = [[], [], []]
        self.prev_cutoff_ns: int | None = None

    def close(self) -> None:
        self._wf.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def advance_to(
        self,
        cutoff_ns: int,
        *,
        support_intervals_s: list[tuple[float, float]] | None = None,
        period_ns: int = 200_000_000,
    ) -> tuple[list[dict[str, Any]], int]:
        win_start = (cutoff_ns - period_ns) if self.prev_cutoff_ns is None else self.prev_cutoff_ns
        # Clear window buckets; retain only frames with win_start < arrival <= cutoff_ns
        # Note: for k=0 we scan from beginning up to cutoff_ns and keep frames in (cutoff_0 - 200ms, cutoff_0]
        win_frames: list[list[float]] = [[], [], []]
        unknown_flags = [False, False, False]

        for event in self._source.through(cutoff_ns):
            direction = event["direction"]
            if direction == "disconnect":
                self._frag.clear()
                continue
            payload = bytes.fromhex(event["hex"])
            if direction == "tx":
                if payload.startswith((b"@REC1 E", b"@REC1 G")):
                    self._source.eof = True
                    break
                continue
            if direction != "rx":
                continue
            self._frag.extend(payload)
            while b"\n" in self._frag:
                pkt, _, self._frag = self._frag.partition(b"\n")
                msg = json.loads(pkt)
                op = msg.get("op")
                if op not in ("B", "T") or not msg.get("ok"):
                    continue
                if msg["boot_id"] != self.run.esp_boot:
                    raise ValueError("Unexpected ESP boot in wire.jsonl")
                if op == "B":
                    self._nonce = msg["nonce"]
                    continue
                if self._nonce is None or self._nonce != msg["nonce"]:
                    continue
                recv_ns = int(event["pc_monotonic_ns"])
                for row in msg["records"]:
                    seq, source_seq, esp_us, config, ch, kind, hexd = row
                    if kind != 3:
                        continue
                    if seq in self._seen:
                        continue
                    self._seen[seq] = True
                    ch0 = int(ch) - 1
                    if ch0 not in (0, 1, 2) or esp_us < 0 or source_seq <= 0:
                        if 0 <= ch0 <= 2:
                            unknown_flags[ch0] = True
                        continue
                    m_read_ns = float(esp_us) * 1000.0 - self.offset_ns
                    m_read_s = (m_read_ns - self.run.origin_ns) * 1e-9
                    if ch0 in self.prev_source_seq:
                        if int(source_seq) != self.prev_source_seq[ch0] + 3:
                            self.seq_holes[ch0].append((self.prev_m_read_s[ch0], m_read_s))
                    self.prev_source_seq[ch0] = int(source_seq)
                    self.prev_m_read_s[ch0] = m_read_s
                    self.last_arr_ns[ch0] = max(self.last_arr_ns[ch0], recv_ns)
                    if win_start < recv_ns <= cutoff_ns:
                        age_ms = (float(recv_ns) - (m_read_ns - float(self.unc_ns))) * 1e-6
                        win_frames[ch0].append(age_ms)

        self.prev_cutoff_ns = cutoff_ns
        ch_window: list[dict[str, Any]] = []
        intervals = support_intervals_s or []
        for ch0 in range(3):
            ages = win_frames[ch0]
            fc = len(ages)
            sc = sum(1 for a in ages if a > self.slow_frame_ms)
            ma = max(ages) if fc > 0 else None
            hole_hit = False
            for h_lo, h_hi in self.seq_holes[ch0]:
                for s_lo, s_hi in intervals:
                    if h_hi >= s_lo and h_lo <= s_hi:
                        hole_hit = True
                        break
                if hole_hit:
                    break
            ch_window.append(dict(
                fresh_count=fc,
                slow_count=sc,
                max_age_ms=ma,
                unknown_timing_or_id=unknown_flags[ch0],
                seq_hole_in_support=hole_hit,
            ))
        return ch_window, max(self.last_arr_ns)


def run_raw_adapter_with_interlock(
    raw_run,
    model_name: str,
    configs: dict[str, Any],
    interlock_cfg: dict[str, Any] | None = None,
    *,
    shift_ms: int = 0,
    until_pi_ns: int | None = None,
) -> dict[str, Any]:
    """End-to-end streaming replay combining WS4 `raw_adapter.iter_ticks` and `FailPassiveInterlockWrapper`."""
    from . import raw_adapter as RA

    cfg = copy.deepcopy(SPEC_V1_CONFIG if interlock_cfg is None else interlock_cfg)
    wrapper = FailPassiveInterlockWrapper(
        model_name, configs, cfg,
        pi_boot=raw_run.pi_boot, esp_boot=raw_run.esp_boot, origin_ns=raw_run.origin_ns,
    )
    probes = RA.read_json(raw_run.imu / "clock.json")
    first_cut = raw_run.origin_ns + RA.FIRST_NS
    init_probes = [p for p in probes if int(p["pc_rx_ns"]) <= first_cut]
    probe0 = min(init_probes, key=lambda p: (p["uncertainty_half_ms"], p["pc_rx_ns"]))
    cal_data = {e["channel"]: e for e in RA.read_json(RA.CALIBRATION)["fit"]}
    cal_lag_ms = (float(cal_data[1]["lag_ms"]), float(cal_data[2]["lag_ms"]), float(cal_data[3]["lag_ms"]))
    drift_ppm = float(cfg.get("clock_drift_bound_ppm", 50.0))

    y_list: list[float] = []
    ym_list: list[np.ndarray] = []
    w_list: list[float] = []
    q_list: list[float] = []
    receipts: list[dict[str, Any]] = []
    s_hist: list[float] = []
    prev_hist: list[int] = []

    with CausalWireMonitor(raw_run, probe=probe0, cal_lag_ms=cal_lag_ms, slow_frame_ms=float(cfg["slow_frame_ms"])) as wmon:
        for physics, timing, obs, ledger in RA.iter_ticks(raw_run, until_pi_ns=until_pi_ns, shift_ms=shift_ms):
            k = int(ledger["k"])
            cutoff_ns = int(ledger["cutoff_pi_ns"])
            s_hist.append(float(obs["s"]))
            prev_hist.append(int(obs["interval_prev"]))

            # Support intervals used at release k (for unresolved seq-hole check)
            sup_ints: list[tuple[float, float]] = []
            ll, lr = int(obs["lag_left"]), int(obs["lag_right"])
            if ll >= 0 and lr >= 0 and prev_hist[ll] >= 0:
                t_lo, t_hi = s_hist[prev_hist[ll]], s_hist[lr]
                if np.isfinite(t_lo) and np.isfinite(t_hi):
                    sup_ints.append((t_lo, t_hi))
            pk = int(obs["interval_prev"])
            if pk >= 0 and np.isfinite(s_hist[pk]) and np.isfinite(s_hist[k]):
                sup_ints.append((s_hist[pk], s_hist[k]))

            ch_win, _ = wmon.advance_to(cutoff_ns, support_intervals_s=sup_ints, period_ns=RA.PERIOD_NS)

            # Bounded causal probe shift interval relative to frozen probe0
            elapsed_s = max(0.0, (cutoff_ns - int(probe0["pc_rx_ns"])) * 1e-9)
            half_bound_ms = float(probe0["uncertainty_half_ms"]) + drift_ppm * 1e-3 * elapsed_s
            shift_int = (float(shift_ms) - half_bound_ms, float(shift_ms) + half_bound_ms)

            tick = {
                "release_index": k,
                "pi_boot": raw_run.pi_boot,
                "esp_boot": raw_run.esp_boot,
                "cutoff_ns": cutoff_ns,
                "ingress_watermark_ns": cutoff_ns,
                "max_used_arrival_ns": int(ledger["evidence_arrival_upper_pi_ns"]),
                "wheel": {
                    "transaction_id": int(ledger["transaction_id"]),
                    "valid": int(ledger["transaction_id"]) >= 0 and np.isfinite(obs["w"]) and np.isfinite(obs["s"]),
                    "new_obs": bool(timing["new_obs"]),
                    "w_mm": float(obs["w"]),
                    "s_s": float(obs["s"]),
                    "h_s": float(obs["h"]),
                    "interval_prev": int(obs["interval_prev"]),
                    "arrival_ns": ledger["encoder_arrival_pi_ns"],
                },
                "obs_tick": obs,
                "channel_window": ch_win,
                "clock": {
                    "shift_interval_ms": shift_int,
                    "unknown_mapping": False,
                    "unbounded_drift": False,
                    "stale_sync": False,
                    "boot_changed": False,
                },
                "receipt_timing": {
                    "compute_done_ns": None,
                    "published_ns": None,
                    "publication_ack": None,
                },
            }
            yk, ym, rec = wrapper.step(tick)
            y_list.append(yk)
            ym_list.append(ym)
            w_list.append(float(obs["w"]))
            q_list.append(float(obs["q_abs"]))
            receipts.append(rec)

    y_arr = np.asarray(y_list, dtype=np.float64)
    ym_arr = np.stack(ym_list, axis=1) if ym_list else np.empty((wrapper.n_members, 0), dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    q_arr = np.asarray(q_list, dtype=np.float64)
    validation = validate_receipt_sequence(
        receipts,
        expected_pi_boot=raw_run.pi_boot,
        expected_esp_boot=raw_run.esp_boot,
        origin_ns=raw_run.origin_ns,
        require_live_timestamps=False,
    )
    return dict(
        y=y_arr,
        y_members=ym_arr,
        w=w_arr,
        q_abs=q_arr,
        receipts=receipts,
        receipt_validation=validation,
        latch_fraction_all=float(np.mean([r["state_after"] != "ACTIVE" for r in receipts])) if receipts else 1.0,
    )
