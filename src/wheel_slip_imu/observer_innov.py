"""AG5-INNOV: span-matched wheel-inertial innovation integrator (physics, few parameters, B1-fitted).

Archived probe (B1 healthy): poll timestamps jitter relative to encoder sampling, so 1-interval wheel speeds
alternate (anti-correlated). AG4 compares the 1-interval wheel speed change with a half-interval-shifted IMU
change: innovation noise 13.1 mm/s rms. Comparing m-interval wheel mean speeds with the trapezoid mean of
IMU speed over exactly the same span gives 4.35 (m=2) / 3.74 (m=3) mm/s rms, while the fault signal only
drops from 17.8 to 12.6 / 9.7 mm/s.

At poll k the IMU change for interval k-1 has arrived (map_lag_dv[k]); with window end e = k-1:
  L_k = (w_e - w_{e-m})/(q_e - q_{e-m})  -  mean_{[q_{e-m}, q_e]} u        (wheel minus IMU mean speed)
  r_k = L_k - L_{k-1}                                                      (change of bias speed, drift-free)
  b_k = phi_k b_{k-1} + r_k,  phi_k = exp(-h/tau)                          (leaky bias-speed level, reset at rest)
  dc_k = soft(b_k, lam*(s0 + s1*|v|)) * h_{k-1}                             (emitted once per interval)
u is IMU speed at poll times accumulated from gain-calibrated changes; only differences over <= m+1
intervals enter r_k, so slow IMU drift cancels. Missing IMU change -> r_k = 0 for affected windows.
"""
from __future__ import annotations

import numpy as np

from .observer_kf import combine_imu, fit_gains, interval_speed

PARAM_NAMES = ("tau", "lam", "s0", "s1")
DEFAULT = dict(tau=1.5, lam=1.0, s0=2.0, s1=0.02, m=2, post=0.75)
V_MOVE = 3.0
REST_V = 1.0


def features(x, gains, m):
    q = np.asarray(x["q"], dtype=np.float64).reshape(-1)
    w = np.asarray(x["w"], dtype=np.float64).reshape(-1)
    n = len(w)
    d = combine_imu(x, gains)  # d[j] = speed change q_{j-1} -> q_j, known at poll j+1
    ok = np.isfinite(d)
    u = np.zeros(n)
    for j in range(1, n):
        u[j] = u[j - 1] + (d[j] if ok[j] else 0.0)
    L = np.full(n, np.nan)  # L[k] uses window ending e=k-1
    vm = np.zeros(n)
    for k in range(m + 1, n):
        e = k - 1
        a = e - m
        span = q[e] - q[a]
        if span <= 1e-6 or not ok[a + 1:e + 1].all():
            continue
        vwin = (w[e] - w[a]) / span
        uim = np.trapezoid(u[a:e + 1], q[a:e + 1]) / span
        L[k] = vwin - uim
        vm[k] = vwin
    r = np.zeros(n)
    for k in range(1, n):
        if np.isfinite(L[k]) and np.isfinite(L[k - 1]):
            r[k] = L[k] - L[k - 1]
    return q, w, r, vm


def run(x, gains, p, return_debug=False):
    q = np.asarray(x["q"], dtype=np.float64).reshape(-1)
    w = np.asarray(x["w"], dtype=np.float64).reshape(-1)
    n = len(w)
    if n < 2:
        return (w.copy(), {}) if return_debug else w.copy()
    m = int(p.get("m", 2))
    tau, lam, s0, s1 = (float(p[k]) for k in PARAM_NAMES)
    post = float(p.get("post", 0.75))
    q, w, r, vm = features(x, gains, m)
    vw = interval_speed(q, w)
    b = 0.0
    corr = 0.0
    C = np.zeros(n)
    bd = np.zeros(n)
    moved = False
    last_move = -1e9
    for k in range(1, n):
        if abs(vw[k]) >= V_MOVE or abs(vw[k - 1]) >= V_MOVE:
            moved = True
            last_move = q[k]
        h = q[k - 1] - q[k - 2] if k >= 2 else 0.0
        rest = abs(vw[k]) < REST_V and abs(vw[k - 1]) < REST_V and (k < 2 or abs(vw[k - 2]) < REST_V)
        if rest and (q[k] - last_move) > post:
            b = 0.0
        else:
            phi = float(np.exp(-max(h, 0.0) / tau))
            b = phi * b + r[k]
        active = moved and (q[k] - last_move) <= post
        if active and h > 0:
            thr = lam * (s0 + s1 * abs(vm[k]))
            be = np.sign(b) * max(0.0, abs(b) - thr)
            corr += be * h
        C[k] = corr
        bd[k] = b
    pos = w - C
    pos[0] = w[0]
    if return_debug:
        return pos, dict(C=C, B=bd, sdB=np.zeros(n), d=r, vw=vw)
    return pos


def training_loss(items, gains, p):
    errs = {"healthy": [], "startup": [], "prestop": []}
    for it in items:
        x = it["x"]
        C = x["w"] - run(x, gains, p)
        k = int(it["park_index"])
        A = float(np.asarray(it["target_offset"])[k])
        errs[it["family"]].append(abs(C[k] - A))
    return np.mean(errs["healthy"]) + np.mean(errs["startup"]) + np.mean(errs["prestop"])


def fit(training, init=None, maxiter=500, verbose=False, fixed=None, ms=(2, 3)):
    from scipy.optimize import minimize

    gains = fit_gains(training)
    best = None
    for m in ms:
        base = dict(DEFAULT, m=m)
        if init:
            base.update(init)
        names = [k for k in PARAM_NAMES if not (fixed and k in fixed)]
        if fixed:
            base.update(fixed)
        z0 = np.log([base[k] for k in names])

        def unpack(z):
            p = dict(base)
            p.update({k: float(np.exp(v)) for k, v in zip(names, z)})
            return p

        def obj(z):
            if np.any(np.abs(z) > 9):
                return 1e6
            return training_loss(training, gains, unpack(z))

        res = minimize(obj, z0, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-3))
        p = unpack(res.x)
        if verbose:
            print("m", m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}, "loss", round(float(res.fun), 3), flush=True)
        if best is None or res.fun < best[0]:
            best = (float(res.fun), p)
    return dict(gains=gains, params=best[1], loss=best[0])


def predict(x, cfg):
    return run(x, cfg["gains"], cfg["params"])
