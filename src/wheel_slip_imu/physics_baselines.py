"""WS2 Classical Physics Baselines on the Aligned Encoder Transaction Clock (s/h).

Implements three canonical, strictly causal, low-parameter physical estimators:
  - P1 (P1_no_tilt, P1_with_tilt): Accel/decel-gated local inertial velocity integration /
    complementary filter with Garrote deadzone shrinkage.
  - P2 (P2_no_tilt, P2_with_tilt, plus P2pos_with_tilt counterpart): Aligned-clock
    simplified Error-State Kalman Filter (ESKF) with online IMU acceleration-bias state,
    transient wheel-slip speed decay, and exact Joseph-form Schmidt-Kalman decoupled ZUPT
    (guaranteeing delta_B_zupt == 0.0 mm identically at rest).
  - P3 (P3_no_tilt, P3_with_tilt): Classical CFAR / Neyman-Pearson Fault Detection & Isolation
    (3-channel conservative same-sign 1-step & span-2 innovations) + shadow-anchored inertial
    bridging (bit-exact Wheel output when no fault is triggered).

All estimators accept the exact causal observation dictionary returned by Ch.24's
`interface.read_case(slot, frozen_x, shift_ms)` and strictly satisfy:
  1. Strict causality (no future polls, no laser, no setpoints, no healthy twin);
  2. Prefix invariance error < 1e-6 mm (exact 0.0 mm);
  3. Exact direction antisymmetry max|f(-x) + f(x)| < 1e-9 mm;
  4. Exact `no_imu` degeneration to calibrated Wheel (max|f(no_imu) - w| == 0.0 mm).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import numpy as np
try:
    from scipy.optimize import minimize
except ImportError:  # pragma: no cover - scipy only needed for optional refitting
    minimize = None
from .aligned_physics import wheel_velocity

PRIMARY_MODELS = (
    "CF_DZ_NoTilt",
    "CF_DZ_Tilt",
    "ESKF_ZUPT_NoTilt",
    "ESKF_ZUPT_Tilt",
    "FDI_Bridge_NoTilt",
    "FDI_Bridge_Tilt",
)
ALL_PHYSICS_MODELS = PRIMARY_MODELS + ("ESKF_Pos_Tilt",)

V_REST = 1.0   # mm/s rest wheel-speed gate (same convention as archived KF2/KF3/INNOV)
D_REST = 5.0   # mm/s rest IMU-increment gate
LAG_SUP_MIN = 0.55


# ==============================================================================
# Shared Causal Physical Signal Processing (3-ch Fusion, Spatial Tilt, Span-2)
# ==============================================================================
def _tightest_pair(cal: dict[int, float], weights: dict[int, float]) -> tuple[int, int]:
    """Select the pair of channels with minimum absolute disagreement (exact odd-symmetric)."""
    keys = list(cal.keys())
    if len(keys) == 2:
        return keys[0], keys[1]
    best_key = None
    best_pair = (keys[0], keys[1])
    for idx_a in range(len(keys)):
        for idx_b in range(idx_a + 1, len(keys)):
            a, b = keys[idx_a], keys[idx_b]
            key = (abs(cal[a] - cal[b]), -(weights[a] + weights[b]))
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (a, b)
    return best_pair


def _signed_agreement(d: float, u: float, v: float) -> float:
    """Conservative same-sign innovation across a channel pair (exact odd-symmetric)."""
    a, b = d - u, d - v
    return float(np.sign(a) * min(abs(a), abs(b))) if a * b > 0.0 else 0.0


def fit_gains_and_beta(training_cases: list[dict]) -> tuple[list[float], float]:
    """Fit 3-channel IMU gains and rail linear spatial tilt beta strictly on healthy training legs.

    - Channel gains use the exact Ch.24 aligned `fit_gains` nested-median estimator.
    - Spatial tilt `beta` [s^-2] in `Delta_a(w) = beta * (w - w0)` is fitted by zero-intercept
      least squares on post-motion static intervals detected purely from wheel velocity.
    """
    gains, _ = C2M.fit_gains(training_cases)
    disps, accs = [], []
    for c in training_cases:
        if c["family"] != "healthy":
            continue
        x = c["x"]
        v = wheel_velocity(x)
        h, prev = x["h"], x["interval_prev"]
        lag_l, lag_r = x["lag_left"], x["lag_right"]
        w, s = x["w"], x["s"]
        moved = np.flatnonzero(np.isfinite(v) & (np.abs(v) >= 3.0))
        if len(moved) == 0:
            continue
        last_m = int(moved[-1])
        t_stop = s[last_m]
        disp = float(w[last_m] - w[0])
        if abs(disp) < 20.0:
            continue
        ch_rates = []
        for ch in range(3):
            num, den = 0.0, 0.0
            for k in range(1, len(w)):
                p, e = lag_l[k], lag_r[k]
                if e < 0:
                    continue
                pp = prev[p]
                if pp < 0:
                    continue
                if s[pp] >= t_stop + 1.0 and s[e] <= t_stop + 5.0:
                    if x["map_lag_support"][k, ch] >= LAG_SUP_MIN and np.isfinite(x["map_lag_dv"][k, ch]):
                        num += x["map_lag_dv"][k, ch] * gains[ch]
                        den += 0.5 * (h[p] + h[e])
            if den > 0.5:
                ch_rates.append(num / den)
        if len(ch_rates) >= 2:
            disps.append(disp)
            accs.append(float(np.median(ch_rates)))
    disps_arr = np.asarray(disps, dtype=float)
    accs_arr = np.asarray(accs, dtype=float)
    denom = float(np.dot(disps_arr, disps_arr))
    beta = float(np.dot(disps_arr, accs_arr) / denom) if len(disps_arr) >= 3 and denom > 0.0 else 0.0
    return [float(g) for g in gains], beta


def extract_aligned_imu_stream(x: dict, gains: list[float], beta: float = 0.0,
                               use_direct_fallback: bool = True) -> dict:
    """Extract strictly causal, prefix-invariant, exact-odd fused IMU kinematics on clock s/h.

    At release k (lag_right[k] = e, lag_left[k] = p, interval_prev[p] = pp):
      - Primary source: `map_lag_dv[k, :]` with support >= 0.55 (>= 2 channels).
      - Fallback (if < 2 lag channels valid): `direct_dv[e, :]` with `direct_valid[e, :]` (>= 2 ch).
      - Optional rail spatial tilt subtraction: exact piecewise-linear integral of
        `Delta_a(t) = beta * (w(t) - w[0])` over `[s[pp], s[p], s[e]]`.
      - 3-channel robust fusion via tightest pair (inherently rejects single-IMU impulse faults).
      - Exact causal span-2 innovation `r2[k]` over intervals `(pp, p, e)`.
    """
    w = np.asarray(x["w"], dtype=float)
    h = np.asarray(x["h"], dtype=float)
    prev = np.asarray(x["interval_prev"], dtype=int)
    lag_l = np.asarray(x["lag_left"], dtype=int)
    lag_r = np.asarray(x["lag_right"], dtype=int)
    n = len(w)
    v = wheel_velocity(x)

    d_fused = np.full(n, np.nan)
    r_cons = np.full(n, np.nan)
    trust = np.zeros(n)
    has_imu = np.zeros(n, dtype=bool)
    w0 = w[0]

    for k in range(1, n):
        e = int(lag_r[k])
        p = int(lag_l[k])
        if e < 0 or p < 0:
            continue
        pp = int(prev[p])
        if pp < 0:
            continue

        cal: dict[int, float] = {}
        wts: dict[int, float] = {}
        for ch in range(3):
            sup = x["map_lag_support"][k, ch]
            val = x["map_lag_dv"][k, ch]
            if np.isfinite(sup) and sup >= LAG_SUP_MIN and np.isfinite(val):
                cal[ch] = float(val) * gains[ch]
                wts[ch] = float(sup)

        if len(cal) < 2 and use_direct_fallback and ("direct_dv" in x) and ("direct_valid" in x):
            cal = {}
            wts = {}
            for ch in range(3):
                if x["direct_valid"][e, ch] and np.isfinite(x["direct_dv"][e, ch]):
                    cal[ch] = float(x["direct_dv"][e, ch]) * gains[ch]
                    wts[ch] = 0.85

        if len(cal) < 2:
            continue

        if beta != 0.0:
            a_pp = beta * (w[pp] - w0)
            a_p = beta * (w[p] - w0)
            a_e = beta * (w[e] - w0)
            tilt_dv = h[p] * (a_pp / 6.0 + a_p / 3.0) + h[e] * (a_p / 3.0 + a_e / 6.0)
            for ch in cal:
                cal[ch] -= tilt_dv

        i, j = _tightest_pair(cal, wts)
        u_c, z_c = cal[i], cal[j]
        avg = 0.5 * (u_c + z_c)
        tr = 1.0 / (1.0 + ((u_c - z_c) / (5.0 + 0.25 * abs(avg))) ** 2)
        d_fused[k] = avg
        trust[k] = tr
        has_imu[k] = True
        if np.isfinite(v[e]) and np.isfinite(v[p]):
            r_cons[k] = _signed_agreement(v[e] - v[p], u_c, z_c)

    # Causal span-2 innovation on tilt-corrected fused increments
    r2 = np.full(n, np.nan)
    d_by_end = np.full(n, np.nan)
    for k in range(1, n):
        e = int(lag_r[k])
        if e >= 0 and has_imu[k]:
            d_by_end[e] = d_fused[k]
        if e < 0:
            continue
        p = int(prev[e])
        if p < 0:
            continue
        pp = int(prev[p])
        if pp < 0:
            continue
        if (np.isfinite(d_by_end[e]) and np.isfinite(d_by_end[p])
                and np.isfinite(v[e]) and np.isfinite(v[p]) and np.isfinite(v[pp])):
            l0 = v[pp]
            l1 = v[p] - d_by_end[p]
            l2 = v[e] - (d_by_end[p] + d_by_end[e])
            hp0, hp1, hp2 = h[pp], h[p], h[e]
            if hp0 > 0.0 and hp1 > 0.0 and hp2 > 0.0:
                r2[k] = (hp1 * l1 + hp2 * l2) / (hp1 + hp2) - (hp0 * l0 + hp1 * l1) / (hp0 + hp1)

    return dict(w=w, h=h, lag_l=lag_l, lag_r=lag_r, v=v, d_fused=d_fused,
                r_cons=r_cons, r2=r2, trust=trust, has_imu=has_imu)


# ==============================================================================
# Baseline P1: Accel/Decel-Gated Local Inertial Velocity Integration / Complementary Filter
# ==============================================================================
def run_p1_stream(st: dict, p: dict, return_margin: bool = False):
    """P1: 5 fitted parameters (a_gate, s0, s1, s2, k_trig) + fixed (tau_open=12, tau_cruise=0.25, t_max=2.6)."""
    w, h, lag_l, lag_r = st["w"], st["h"], st["lag_l"], st["lag_r"]
    v, d_fused, r_cons, trust, has_imu = st["v"], st["d_fused"], st["r_cons"], st["trust"], st["has_imu"]
    n = len(w)

    a_gate = float(p["a_gate"])
    s0 = float(p["s0"])
    s1 = float(p["s1"])
    s2 = float(p["s2"])
    k_trig = float(p["k_trig"])
    tau_open = float(p.get("tau_open", 12.0))
    tau_cruise = float(p.get("tau_cruise", 0.25))
    t_max = float(p.get("t_max", 2.6))

    u = 0.0
    last_e = -1
    gate_open = False
    slip_confirmed = False
    open_dur = 0.0
    corr = 0.0
    C = np.zeros(n)
    max_b_ratio = 0.0
    max_r_ratio = 0.0

    for k in range(1, n):
        e = int(lag_r[k])
        p_idx = int(lag_l[k])
        if e >= 0 and p_idx >= 0 and has_imu[k] and np.isfinite(v[e]) and np.isfinite(v[p_idx]):
            he = h[e]
            hp = h[p_idx]
            hbar = 0.5 * (hp + he)
            de = d_fused[k]
            tr = trust[k]
            r1 = r_cons[k] if np.isfinite(r_cons[k]) else 0.0

            is_rest = (abs(v[e]) < V_REST) and (abs(v[p_idx]) < V_REST) and (abs(de) < D_REST)
            if is_rest:
                u = v[e]
                gate_open = False
                slip_confirmed = False
                open_dur = 0.0
            else:
                if last_e != p_idx:
                    u = v[p_idx]
                u_pred = u + de
                b_pred = v[e] - u_pred
                vref = max(abs(v[e]), abs(u_pred), abs(v[p_idx]))
                thr = s0 + s1 * vref + s2 * abs(de)
                acc_imu = abs(de) / max(hbar, 0.05)

                r_ratio = tr * abs(r1) / (k_trig * thr)
                if return_margin and r_ratio > max_r_ratio:
                    max_r_ratio = r_ratio

                innov_trig = (r_ratio >= 1.0)
                if innov_trig or (gate_open and abs(b_pred) >= k_trig * thr):
                    slip_confirmed = True

                want_open = (acc_imu >= a_gate) or innov_trig or (
                    slip_confirmed and (abs(b_pred) >= thr) and (open_dur < t_max)
                )
                if open_dur >= t_max and not innov_trig:
                    want_open = False

                if want_open:
                    gate_open = True
                    open_dur += he
                    if abs(v[e]) < V_REST and (u_pred * u <= 0.0):
                        u_pred = 0.0
                    alpha_o = 1.0 - np.exp(-he / tau_open) if tau_open < 1e4 else 0.0
                    u = u_pred + alpha_o * (v[e] - u_pred)
                    b = v[e] - u
                    ab = abs(b)
                    if return_margin:
                        br = ab / thr
                        if br > max_b_ratio:
                            max_b_ratio = br
                    if ab > thr:
                        b_emit = tr * b * (1.0 - (thr / ab) ** 2)
                        corr += b_emit * he
                else:
                    gate_open = False
                    slip_confirmed = False
                    open_dur = 0.0
                    alpha_c = 1.0 - np.exp(-he / tau_cruise) if tau_cruise > 1e-4 else 1.0
                    u = u_pred + alpha_c * (v[e] - u_pred)
            last_e = e
        elif e >= 0 and not has_imu[k]:
            gate_open = False
            slip_confirmed = False
            open_dur = 0.0
            if np.isfinite(v[e]):
                u = v[e]
            last_e = e
        C[k] = corr

    pos = w - C
    pos[0] = w[0]
    if return_margin:
        return pos, max(max_b_ratio, max_r_ratio)
    return pos


# ==============================================================================
# Baseline P2: Aligned-Clock Decoupled-ZUPT Simplified ESKF
# ==============================================================================
def run_p2_vel_stream(st: dict, p: dict, return_margin: bool = False, return_debug: bool = False):
    """P2 (B1-CV winner): 4-state [u, b, B, a] aligned velocity-domain ESKF with decoupled Schmidt-Kalman ZUPT."""
    w, h, lag_l, lag_r = st["w"], st["h"], st["lag_l"], st["lag_r"]
    v, d_fused, trust, has_imu = st["v"], st["d_fused"], st["trust"], st["has_imu"]
    n = len(w)

    sd_d = float(p["sd_d"])
    alpha_d = float(p["alpha_d"])
    sv0 = float(p.get("sv0", 1.5))
    alpha_v = float(p.get("alpha_v", 0.01))
    sb0 = float(p["sb0"])
    beta_b = float(p["beta_b"])
    sa = float(p["sa"])
    tau_b = float(p["tau_b"])
    lam = float(p["lam"])
    d_quiet = float(p.get("d_quiet", 4.0))

    s = np.array([0.0, 0.0, 0.0, 0.0])  # [u, b, B, a]
    P = np.diag([1.0, 1e-2, 1e-4, 1.0])
    F = np.eye(4)

    C = np.zeros(n)
    corr = 0.0
    seen_imu = False
    max_ratio = 0.0
    if return_debug:
        dbg = dict(rest=np.zeros(n, dtype=bool), u_before_zupt=np.zeros(n), u_after_zupt=np.zeros(n),
                   B_before_zupt=np.zeros(n), B_after_zupt=np.zeros(n), delta_B_zupt=np.zeros(n),
                   C_emitted=np.zeros(n), a_bias=np.zeros(n))

    for k in range(1, n):
        e = int(lag_r[k])
        p_idx = int(lag_l[k])
        if e >= 0 and p_idx >= 0 and np.isfinite(v[e]) and np.isfinite(v[p_idx]):
            he = h[e]
            hp = h[p_idx]
            hbar = 0.5 * (hp + he)
            if not has_imu[k]:
                s[0] = v[e]
                s[1] = 0.0
            else:
                seen_imu = True
                de = d_fused[k]
                tr = trust[k]
                ad_raw = max(abs(de), abs(v[e] - v[p_idx]))
                ad = max(0.0, ad_raw - d_quiet)
                phi = float(np.exp(-he / tau_b))
                F[0, 3] = -hbar
                F[1, 1] = phi
                F[2, 1] = he * phi

                sp0_v = s[0] - hbar * s[3] + de
                sp1_v = phi * s[1]
                sp2_v = s[2] + he * phi * s[1]
                sp3_v = s[3]

                sd_u = (sd_d + alpha_d * abs(de)) / max(np.sqrt(tr), 0.1)
                sd_b = sb0 + beta_b * ad
                qu, qb, qa = sd_u * sd_u, sd_b * sd_b, sa * sa * he

                P = (F @ P) @ F.T
                P[0, 0] += qu
                P[1, 1] += qb
                P[1, 2] += he * qb
                P[2, 1] += he * qb
                P[2, 2] += he * he * qb
                P[3, 3] += qa

                # Velocity measurement update: v[e] = u_e + b_e, decoupling B from retrospective u-drift
                R = (sv0 + alpha_v * abs(v[e])) ** 2
                pv = P[:, 0] + P[:, 1]
                S = pv[0] + pv[1] + R
                K = pv / S
                K[2] = he * K[1]
                innov = v[e] - (sp0_v + sp1_v)
                s[0] = sp0_v + K[0] * innov
                s[1] = sp1_v + K[1] * innov
                s[2] = sp2_v + K[2] * innov
                s[3] = sp3_v + K[3] * innov
                P = P - np.outer(K, pv) - np.outer(pv, K) + S * np.outer(K, K)

                # Exact Joseph-form Schmidt-Kalman Decoupled ZUPT: K[2] == 0 => delta_B_zupt == 0.0
                is_rest = (abs(v[e]) < V_REST) and (abs(v[p_idx]) < V_REST) and (abs(de) < D_REST)
                u_pre, B_pre = float(s[0]), float(s[2])
                if is_rest:
                    for idx_r in (0, 1):
                        R_r = 0.25
                        pv_r = P[:, idx_r].copy()
                        Sr = pv_r[idx_r] + R_r
                        Kr = pv_r / Sr
                        Kr[2] = 0.0
                        s = s - Kr * s[idx_r]
                        P = P - np.outer(Kr, pv_r) - np.outer(pv_r, Kr) + Sr * np.outer(Kr, Kr)
                P = 0.5 * (P + P.T)
                b_post = s[1]
                sd_b_post = np.sqrt(max(P[1, 1], 1e-12))
                thr = lam * sd_b_post
                ab = abs(b_post)
                if not is_rest:
                    if return_margin:
                        r = ab / thr
                        if r > max_ratio:
                            max_ratio = r
                    if ab > thr:
                        b_emit = tr * b_post * (1.0 - (thr / ab) ** 2)
                        corr += b_emit * he
                if return_debug:
                    dbg["rest"][k] = is_rest
                    dbg["u_before_zupt"][k] = u_pre
                    dbg["u_after_zupt"][k] = float(s[0])
                    dbg["B_before_zupt"][k] = B_pre
                    dbg["B_after_zupt"][k] = float(s[2])
                    dbg["delta_B_zupt"][k] = float(s[2]) - B_pre
                    dbg["C_emitted"][k] = corr
                    dbg["a_bias"][k] = float(s[3])
        C[k] = corr if seen_imu else 0.0

    pos = w - C
    pos[0] = w[0]
    if return_debug:
        return pos, dbg
    if return_margin:
        return pos, max_ratio
    return pos


def run_p2_pos_stream(st: dict, p: dict, return_margin: bool = False, return_debug: bool = False):
    """P2pos (5-state KF3 direct counterpart): [p, u, b, B, a] measuring w[e]=p+B, decoupled ZUPT (K_p=K_B=0)."""
    w, h, lag_l, lag_r = st["w"], st["h"], st["lag_l"], st["lag_r"]
    v, d_fused, trust, has_imu = st["v"], st["d_fused"], st["trust"], st["has_imu"]
    n = len(w)

    sd_d = float(p["sd_d"])
    alpha_d = float(p["alpha_d"])
    sp0 = float(p.get("sp0", 0.25))
    tau_w = float(p.get("tau_w", 0.005))
    sb0 = float(p["sb0"])
    beta_b = float(p["beta_b"])
    sa = float(p["sa"])
    tau_b = float(p["tau_b"])
    lam = float(p["lam"])
    d_quiet = float(p.get("d_quiet", 4.0))

    s = np.array([w[0], 0.0, 0.0, 0.0, 0.0])  # [p, u, b, B, a]
    P = np.diag([1e-4, 1.0, 1e-2, 1e-4, 1.0])
    F = np.eye(5)

    C = np.zeros(n)
    emitted = 0.0
    seen_imu = False
    max_ratio = 0.0
    if return_debug:
        dbg = dict(rest=np.zeros(n, dtype=bool), u_before_zupt=np.zeros(n), u_after_zupt=np.zeros(n),
                   B_before_zupt=np.zeros(n), B_after_zupt=np.zeros(n), delta_B_zupt=np.zeros(n),
                   C_emitted=np.zeros(n), a_bias=np.zeros(n))

    for k in range(1, n):
        e = int(lag_r[k])
        p_idx = int(lag_l[k])
        if e >= 0 and p_idx >= 0 and np.isfinite(v[e]) and np.isfinite(v[p_idx]):
            he = h[e]
            hp = h[p_idx]
            hbar = 0.5 * (hp + he)
            if not has_imu[k]:
                s[0] = w[e] - s[3]
                s[1] = v[e]
                s[2] = 0.0
            else:
                seen_imu = True
                de = d_fused[k]
                tr = trust[k]
                ad_raw = max(abs(de), abs(v[e] - v[p_idx]))
                ad = max(0.0, ad_raw - d_quiet)
                phi = float(np.exp(-he / tau_b))
                F[0, 1] = he
                F[0, 4] = -he * hbar
                F[1, 4] = -hbar
                F[2, 2] = phi
                F[3, 2] = he * phi

                sp0_v = s[0] + he * s[1] - he * hbar * s[4] + he * de
                sp1_v = s[1] - hbar * s[4] + de
                sp2_v = phi * s[2]
                sp3_v = s[3] + he * phi * s[2]
                sp4_v = s[4]

                sd_u = (sd_d + alpha_d * abs(de)) / max(np.sqrt(tr), 0.1)
                sd_b = sb0 + beta_b * ad
                qu, qb, qa = sd_u * sd_u, sd_b * sd_b, sa * sa * he

                P = (F @ P) @ F.T
                P[0, 0] += he * he * qu
                P[0, 1] += he * qu
                P[1, 0] += he * qu
                P[1, 1] += qu
                P[2, 2] += qb
                P[2, 3] += he * qb
                P[3, 2] += he * qb
                P[3, 3] += he * he * qb
                P[4, 4] += qa

                R = (sp0 + tau_w * abs(v[e])) ** 2
                pv = P[:, 0] + P[:, 3]
                S = pv[0] + pv[3] + R
                K = pv / S
                innov = w[e] - (sp0_v + sp3_v)
                s[0] = sp0_v + K[0] * innov
                s[1] = sp1_v + K[1] * innov
                s[2] = sp2_v + K[2] * innov
                s[3] = sp3_v + K[3] * innov
                s[4] = sp4_v + K[4] * innov
                P = P - np.outer(K, pv)

                is_rest = (abs(v[e]) < V_REST) and (abs(v[p_idx]) < V_REST) and (abs(de) < D_REST)
                u_pre, B_pre = float(s[1]), float(s[3])
                if is_rest:
                    for idx_r in (1, 2):
                        R_r = 0.25
                        pv_r = P[:, idx_r].copy()
                        Sr = pv_r[idx_r] + R_r
                        Kr = pv_r / Sr
                        Kr[0] = 0.0
                        Kr[3] = 0.0  # decouple p and B => delta_B_zupt == 0.0
                        s = s - Kr * s[idx_r]
                        P = P - np.outer(Kr, pv_r) - np.outer(pv_r, Kr) + Sr * np.outer(Kr, Kr)
                P = 0.5 * (P + P.T)
                B = s[3]
                sdB = np.sqrt(max(P[3, 3], 1e-12))
                thr = lam * sdB
                ab = abs(B)
                if return_margin:
                    r = ab / thr
                    if r > max_ratio:
                        max_ratio = r
                emitted = B * (1.0 - (thr / ab) ** 2) if ab > thr else 0.0
                if return_debug:
                    dbg["rest"][k] = is_rest
                    dbg["u_before_zupt"][k] = u_pre
                    dbg["u_after_zupt"][k] = float(s[1])
                    dbg["B_before_zupt"][k] = B_pre
                    dbg["B_after_zupt"][k] = float(s[3])
                    dbg["delta_B_zupt"][k] = float(s[3]) - B_pre
                    dbg["C_emitted"][k] = emitted
                    dbg["a_bias"][k] = float(s[4])
        C[k] = emitted if seen_imu else 0.0

    pos = w - C
    pos[0] = w[0]
    if return_debug:
        return pos, dbg
    if return_margin:
        return pos, max_ratio
    return pos


# ==============================================================================
# Baseline P3: Classic CFAR FDI (3-ch conservative r1 & span-2 r2) + Inertial Bridging
# ==============================================================================
def run_p3_stream(st: dict, p: dict):
    """P3: Classical CFAR/Neyman-Pearson FDI detector + shadow-anchored inertial bridging.

    Outside confirmed fault intervals, emits strictly 0.0 mm (bit-exact calibrated Wheel).
    Maintains a bounded (<= 2 ticks) uncorrupted shadow reference velocity `u_ref` during mild
    pre-trigger divergence so ramp/triangular faults are anchored at the true pre-slip speed.
    """
    w, h, lag_l, lag_r = st["w"], st["h"], st["lag_l"], st["lag_r"]
    v, d_fused, r_cons, r2, trust, has_imu = st["v"], st["d_fused"], st["r_cons"], st["r2"], st["trust"], st["has_imu"]
    n = len(w)

    s0 = float(p["s0"])
    s1 = float(p["s1"])
    s2 = float(p["s2"])
    z_trig = float(p["z_trig"])
    w2 = float(p["w2"])
    z_exit = float(p["z_exit"])
    t_max = float(p.get("t_max", 2.8))
    pre_max_ticks = 2

    bridging = False
    slip_sign = 0.0
    u_bridge = 0.0
    bridge_dur = 0.0
    u_ref = 0.0
    last_e = -1
    pre_ticks = 0
    pre_buf: list[tuple[float, float]] = []
    corr = 0.0
    C = np.zeros(n)

    for k in range(1, n):
        e = int(lag_r[k])
        p_idx = int(lag_l[k])
        if e >= 0 and p_idx >= 0 and has_imu[k] and np.isfinite(v[e]) and np.isfinite(v[p_idx]):
            he = h[e]
            de = d_fused[k]
            tr = trust[k]
            r1 = r_cons[k] if np.isfinite(r_cons[k]) else 0.0
            r2k = r2[k] if np.isfinite(r2[k]) else 0.0
            is_rest = (abs(v[e]) < V_REST) and (abs(v[p_idx]) < V_REST) and (abs(de) < D_REST)

            vref = max(abs(v[e]), abs(v[p_idx]))
            sig = s0 + s1 * vref + s2 * abs(de)
            z1 = tr * abs(r1) / sig
            z2 = tr * abs(r2k) / sig
            stat = float(np.sqrt(z1 * z1 + (w2 * z2) ** 2))

            if not bridging:
                if is_rest:
                    u_ref = v[e]
                    pre_ticks = 0
                    pre_buf = []
                else:
                    if last_e != p_idx:
                        u_ref = v[p_idx]
                        pre_ticks = 0
                        pre_buf = []
                    u_cand = u_ref + de
                    b_cand = v[e] - u_cand
                    if stat >= z_trig:
                        sgn_src = b_cand if abs(b_cand) >= abs(r1) else (r1 if z1 >= w2 * z2 else r2k)
                        if abs(sgn_src) > 0.0:
                            slip_sign = float(np.sign(sgn_src))
                            if b_cand * slip_sign > 0.0:
                                u_bridge = u_cand
                                for pb, ph in pre_buf:
                                    if pb * slip_sign > 0.0:
                                        corr += pb * ph
                                b = b_cand
                            else:
                                u_bridge = v[p_idx] + de
                                b = v[e] - u_bridge
                            if b * slip_sign > 0.0:
                                bridging = True
                                bridge_dur = he + sum(ph for _, ph in pre_buf)
                                corr += b * he
                        pre_ticks = 0
                        pre_buf = []
                    else:
                        if (abs(b_cand) >= 0.9 * sig or tr * abs(r1) >= 0.9 * sig) and pre_ticks < pre_max_ticks:
                            u_ref = u_cand
                            pre_ticks += 1
                            pre_buf.append((b_cand, he))
                        else:
                            u_ref = v[e]
                            pre_ticks = 0
                            pre_buf = []
            else:
                u_prev = u_bridge
                u_bridge = u_bridge + de
                bridge_dur += he
                b = v[e] - u_bridge
                stopped_cross = (abs(v[e]) < V_REST) and (u_bridge * u_prev <= 0.0)
                if is_rest or stopped_cross or (bridge_dur > t_max) or (b * slip_sign <= z_exit * sig):
                    bridging = False
                    slip_sign = 0.0
                    bridge_dur = 0.0
                    u_ref = v[e]
                    pre_ticks = 0
                    pre_buf = []
                else:
                    corr += b * he
            last_e = e
        elif e >= 0 and not has_imu[k]:
            bridging = False
            slip_sign = 0.0
            bridge_dur = 0.0
            pre_ticks = 0
            pre_buf = []
            if np.isfinite(v[e]):
                u_ref = v[e]
            last_e = e
        C[k] = corr

    pos = w - C
    pos[0] = w[0]
    return pos


# ==============================================================================
# B1-Only Parameter Fitting (Zero Exposure to B2+B3 or Laser)
# ==============================================================================
def _margin_safe_loss(streams, fn, p, target_ratio=0.85):
    eh_park, eh_peak, es, ep = [], [], [], []
    max_hr = 0.0
    for fam, kpark, A, st in streams:
        if fam == "healthy":
            y, hr = fn(st, p, return_margin=True)
            C = st["w"] - y
            eh_park.append(abs(C[kpark]))
            eh_peak.append(float(np.max(np.abs(C))))
            if hr > max_hr:
                max_hr = hr
        else:
            y = fn(st, p, return_margin=False)
            C = st["w"] - y
            if fam == "startup":
                es.append(abs(C[kpark] - A))
            else:
                ep.append(abs(C[kpark] - A))
    pen = 20.0 * max(0.0, max_hr - target_ratio)
    return (3.0 * float(np.mean(eh_park)) + 1.5 * float(np.max(eh_park))
            + 1.0 * float(np.mean(eh_peak)) + float(np.mean(es)) + float(np.mean(ep)) + pen)


def _healthy_safe_loss(streams, fn, p):
    eh_park, eh_peak, es, ep = [], [], [], []
    for fam, kpark, A, st in streams:
        y = fn(st, p)
        C = st["w"] - y
        if fam == "healthy":
            eh_park.append(abs(C[kpark]))
            eh_peak.append(float(np.max(np.abs(C))))
        elif fam == "startup":
            es.append(abs(C[kpark] - A))
        else:
            ep.append(abs(C[kpark] - A))
    return (3.0 * float(np.mean(eh_park)) + 1.5 * float(np.max(eh_park))
            + 1.0 * float(np.mean(eh_peak)) + float(np.mean(es)) + float(np.mean(ep)))


def fit_model(model_name: str, training_cases: list[dict]) -> dict:
    """Fit a physical baseline strictly on the provided B1 training_cases (no laser used)."""
    use_tilt = model_name.endswith("_with_tilt")
    gains, beta = fit_gains_and_beta(training_cases)
    if not use_tilt:
        beta = 0.0
    streams = [
        (it["family"], int(it["park_index"]), float(it["target_offset"][int(it["park_index"])]),
         extract_aligned_imu_stream(it["x"], gains, beta))
        for it in training_cases
    ]

    if model_name.startswith("P1_"):
        names = ("a_gate", "s0", "s1", "s2", "k_trig")
        bounds = dict(a_gate=(20.0, 90.0), s0=(1.5, 7.0), s1=(0.004, 0.04), s2=(0.02, 0.18), k_trig=(1.1, 3.0))
        fixed = dict(tau_open=12.0, tau_cruise=0.25, t_max=2.6)
        cands = [
            dict(a_gate=35.0, s0=2.5, s1=0.010, s2=0.06, k_trig=1.8),
            dict(a_gate=45.0, s0=3.2, s1=0.012, s2=0.08, k_trig=1.5),
            dict(a_gate=30.0, s0=3.8, s1=0.008, s2=0.05, k_trig=1.4),
            dict(a_gate=55.0, s0=2.8, s1=0.015, s2=0.10, k_trig=2.0),
        ]
        best_c = min(cands, key=lambda c: _margin_safe_loss(streams, run_p1_stream, dict(fixed, **c)))
        base = dict(fixed, **best_c)
        z0 = np.log([base[k] for k in names])

        def unpack(z):
            p = dict(base)
            for k, val in zip(names, z):
                p[k] = float(np.clip(np.exp(val), bounds[k][0], bounds[k][1]))
            return p

        res = minimize(lambda z: 1e6 if np.any(np.abs(z) > 8.0) else _margin_safe_loss(streams, run_p1_stream, unpack(z)),
                       z0, method="Nelder-Mead", options=dict(maxiter=180, xatol=4e-3, fatol=4e-3))
        return dict(model=model_name, use_tilt=use_tilt, gains=gains, beta=beta,
                    params=unpack(res.x), fit_loss=float(res.fun))

    if model_name.startswith("P2_") or model_name.startswith("P2pos_"):
        is_pos = model_name.startswith("P2pos_")
        fn = run_p2_pos_stream if is_pos else run_p2_vel_stream
        names = ("sd_d", "alpha_d", "sb0", "beta_b", "sa", "tau_b", "lam")
        bounds = dict(sd_d=(0.4, 8.0), alpha_d=(0.01, 0.20), sb0=(0.02, 1.5), beta_b=(0.05, 2.5),
                      sa=(0.05, 3.0), tau_b=(0.4, 15.0), lam=(0.2, 4.5))
        if is_pos:
            fixed = dict(sp0=0.25, tau_w=0.005, d_quiet=4.0)
            cands = [
                dict(sd_d=1.5, alpha_d=0.05, sb0=0.15, beta_b=0.50, sa=0.50, tau_b=2.0, lam=1.2),
                dict(sd_d=2.2, alpha_d=0.08, sb0=0.08, beta_b=0.80, sa=0.30, tau_b=3.0, lam=1.8),
                dict(sd_d=1.2, alpha_d=0.04, sb0=0.25, beta_b=0.40, sa=0.80, tau_b=1.2, lam=0.8),
            ]
        else:
            fixed = dict(sv0=1.5, alpha_v=0.01, d_quiet=4.0)
            cands = [
                dict(sd_d=1.5, alpha_d=0.05, sb0=0.15, beta_b=0.55, sa=0.50, tau_b=2.5, lam=1.8),
                dict(sd_d=2.2, alpha_d=0.08, sb0=0.08, beta_b=0.90, sa=0.30, tau_b=4.0, lam=2.4),
                dict(sd_d=1.2, alpha_d=0.04, sb0=0.25, beta_b=0.45, sa=0.80, tau_b=1.5, lam=1.4),
            ]
        best_c = min(cands, key=lambda c: _margin_safe_loss(streams, fn, dict(fixed, **c)))
        base = dict(fixed, **best_c)
        z0 = np.log([base[k] for k in names])

        def unpack(z):
            p = dict(base)
            for k, val in zip(names, z):
                p[k] = float(np.clip(np.exp(val), bounds[k][0], bounds[k][1]))
            return p

        res = minimize(lambda z: 1e6 if np.any(np.abs(z) > 8.0) else _margin_safe_loss(streams, fn, unpack(z)),
                       z0, method="Nelder-Mead", options=dict(maxiter=130, xatol=5e-3, fatol=5e-3))
        return dict(model=model_name, use_tilt=use_tilt, gains=gains, beta=beta,
                    params=unpack(res.x), fit_loss=float(res.fun))

    if model_name.startswith("P3_"):
        healthy_sts = [st for fam, _, _, st in streams if fam == "healthy"]
        best = None
        for s0 in (1.8, 2.2, 2.6):
            for s1 in (0.010, 0.015):
                for s2 in (0.04, 0.08, 0.12):
                    for w2 in (1.2, 1.6):
                        h_max = 0.0
                        for st in healthy_sts:
                            v, d, r1, r2, tr, ok = (st["v"], st["d_fused"], st["r_cons"],
                                                    st["r2"], st["trust"], st["has_imu"])
                            ll, lr = st["lag_l"], st["lag_r"]
                            for k in range(1, len(v)):
                                e, p_idx = int(lr[k]), int(ll[k])
                                if e < 0 or not ok[k] or not (np.isfinite(v[e]) and np.isfinite(v[p_idx])):
                                    continue
                                if abs(v[e]) < V_REST and abs(v[p_idx]) < V_REST and abs(d[k]) < D_REST:
                                    continue
                                sig = s0 + s1 * max(abs(v[e]), abs(v[p_idx])) + s2 * abs(d[k])
                                z1 = tr[k] * abs(r1[k]) / sig if np.isfinite(r1[k]) else 0.0
                                z2 = tr[k] * abs(r2[k]) / sig if np.isfinite(r2[k]) else 0.0
                                stat = float(np.sqrt(z1 * z1 + (w2 * z2) ** 2))
                                if stat > h_max:
                                    h_max = stat
                        for margin in (1.15, 1.25, 1.35):
                            z_trig = margin * h_max
                            for z_exit in (0.10, 0.30, 0.55):
                                p = dict(s0=s0, s1=s1, s2=s2, z_trig=float(z_trig), w2=w2, z_exit=z_exit,
                                         margin=margin, h_max_train=float(h_max), t_max=2.8)
                                loss = _healthy_safe_loss(streams, run_p3_stream, p)
                                if best is None or loss < best[0]:
                                    best = (loss, p)
        return dict(model=model_name, use_tilt=use_tilt, gains=gains, beta=beta,
                    params=best[1], fit_loss=float(best[0]))

    raise ValueError(f"Unknown physical baseline: {model_name}")


def predict_model(model_name: str, x: dict, cfg: dict, return_debug: bool = False):
    """Run strictly causal inference for any classical aligned-clock physical baseline."""
    st = extract_aligned_imu_stream(x, cfg["gains"], cfg["beta"])
    if model_name.startswith(("CF_DZ_", "P1_")):
        return run_p1_stream(st, cfg["params"])
    if model_name.startswith(("ESKF_ZUPT_", "P2_")):
        return run_p2_vel_stream(st, cfg["params"], return_debug=return_debug)
    if model_name.startswith(("ESKF_Pos_", "P2pos_")):
        return run_p2_pos_stream(st, cfg["params"], return_debug=return_debug)
    if model_name.startswith(("FDI_Bridge_", "P3_")):
        return run_p3_stream(st, cfg["params"])
    raise ValueError(f"Unknown physical baseline: {model_name}")


def verify_invariants(model_name: str, cfg: dict, cases: list[dict]) -> dict:
    """Verify hard causal & invariance gates on `cases`:
      1. Prefix invariance < 1e-6 mm;
      2. Exact direction antisymmetry max|f(-x) + f(x)| < 1e-9 mm;
      3. Exact `no_imu` degeneration to Wheel == 0.0 mm.
    """
    worst_prefix = 0.0
    worst_sym = 0.0
    worst_no_imu = 0.0
    sym_slots = sorted({c["slot"] for c in cases})[:12]

    for c in cases:
        x = c["x"]
        y = np.asarray(predict_model(model_name, x, cfg), dtype=float)
        if y.shape != x["w"].shape or not np.isfinite(y).all():
            raise AssertionError(f"Invalid output for {model_name} on {c['case']}")

        # 3. no_imu check across ALL cases
        x_empty = dict(x)
        for key in ("I", "J", "direct_dv", "map_lag_dv", "map_lag_support"):
            x_empty[key] = np.zeros_like(x[key])
        for key in ("valid", "direct_valid"):
            x_empty[key] = np.zeros_like(x[key], dtype=bool)
        y_no = np.asarray(predict_model(model_name, x_empty, cfg), dtype=float)
        worst_no_imu = max(worst_no_imu, float(np.max(np.abs(y_no - x["w"]))))

        if c["slot"] in sym_slots:
            # 2. Direction antisymmetry
            x_neg = dict(x)
            for key in ("w", "I", "J", "direct_dv", "map_lag_dv"):
                x_neg[key] = -np.asarray(x[key], dtype=float)
            y_neg = np.asarray(predict_model(model_name, x_neg, cfg), dtype=float)
            worst_sym = max(worst_sym, float(np.max(np.abs(y + y_neg))))

            # 1. Prefix invariance across multiple cuts
            n = len(y)
            kp = int(c["park_index"])
            cuts = sorted({4, max(5, kp - 3), min(n - 1, kp + 1), n // 2, n - 2})
            for cut in cuts:
                if 3 <= cut < n:
                    x_pre = {k: v[:cut] for k, v in x.items()}
                    y_pre = np.asarray(predict_model(model_name, x_pre, cfg), dtype=float)
                    worst_prefix = max(worst_prefix, float(np.max(np.abs(y[:cut] - y_pre))))

    passed = (worst_prefix < 1e-6) and (worst_sym < 1e-9) and (worst_no_imu < 1e-12)
    return dict(
        model=model_name,
        n_cases_no_imu=len(cases),
        n_slots_prefix_sym=len(sym_slots),
        prefix_max_mm=worst_prefix,
        antisymmetry_max_mm=worst_sym,
        no_imu_wheel_max_mm=worst_no_imu,
        passed=bool(passed),
    )
