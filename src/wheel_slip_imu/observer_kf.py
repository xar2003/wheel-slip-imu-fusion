"""AG5-KF: physics observer for signed wheel-speed bias (few parameters, B1-fitted).

State at interval j: s_j = [u_{j-1}, u_j, b_j]
  u_j  : instantaneous carriage speed at poll time q_j            [mm/s]
  b_j  : wheel speed bias over interval (q_{j-1}, q_j]               [mm/s]
Process : u_j = u_{j-1} + d_j  (d_j = gain-calibrated IMU speed change q_{j-1}->q_j, from map_lag_dv[j+1])
          b_j = b_{j-1} + w_b,  sd(w_b) = sb0 + beta*|d_j|
Measure : vw_j = 0.5*(u_{j-1}+u_j) + b_j + e,  sd(e) = sw0 + alpha*|d_j|   (interval-mean alignment)
Rest    : wheel and IMU quiet -> pseudo-measurements u_j = 0, b_j = 0.
Emission at poll k for interval k-1 (one-poll lag, the IMU change for that interval arrives at k);
optional fixed-lag smoothing revises the last `lag` intervals. The emitted bias speed is soft-thresholded
by lam * posterior sd, multiplied by the interval duration once. Strictly causal and prefix invariant.
"""
from __future__ import annotations

import numpy as np

PARAM_NAMES = ("sd_d", "sw0", "alpha", "sb0", "beta", "lam")
DEFAULT = dict(sd_d=4.0, sw0=4.0, alpha=0.25, sb0=0.5, beta=0.4, lam=1.0, lag=1, miss_sd=60.0)
SUPPORT_MIN = 0.55
REST_V = 1.0


def interval_speed(q, w):
    v = np.zeros(len(w))
    dt = np.diff(q)
    v[1:] = np.where(dt > 1e-6, np.diff(w) / np.where(dt > 1e-6, dt, 1.0), 0.0)
    return v


def combine_imu(x, gains):
    """d_j for interval j (speed change q_{j-1}->q_j); NaN if fewer than two supported channels."""
    n = len(x["q"])
    dv = np.asarray(x["map_lag_dv"], dtype=np.float64) * np.asarray(gains)[None, :]
    sup = np.asarray(x["map_lag_support"], dtype=np.float64)
    ok = (sup >= SUPPORT_MIN) & np.isfinite(dv)
    lagged = np.full(n, np.nan)
    for k in range(n):
        vals = dv[k, ok[k]]
        if len(vals) == 3:
            lagged[k] = float(np.median(vals))
        elif len(vals) == 2:
            lagged[k] = float(vals.mean())
    d = np.full(n, np.nan)
    d[:-1] = lagged[1:]  # map_lag_dv[k] describes interval k-1
    return d


def fit_gains(training, base=(1.0, 1.0, 1.0)):
    """Per-channel LS gain: wheel interval-mean change vs half-shifted IMU change, healthy legs."""
    num = np.zeros(3)
    den = np.zeros(3)
    for it in training:
        if it.get("family") != "healthy":
            continue
        x = it["x"]
        vw = interval_speed(x["q"], x["w"])
        dv = np.asarray(x["map_lag_dv"], dtype=np.float64)
        sup = np.asarray(x["map_lag_support"], dtype=np.float64)
        n = len(vw)
        for k in range(3, n):
            dvw = vw[k - 1] - vw[k - 2]
            for c in range(3):
                if sup[k, c] >= 0.75 and sup[k - 1, c] >= 0.75:
                    h = 0.5 * (dv[k, c] + dv[k - 1, c])
                    if np.isfinite(h) and abs(h) >= 4.0:
                        num[c] += dvw * h
                        den[c] += h * h
    g = np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
    return [float(np.clip(v, 0.75, 1.35)) for v in g]


def run(x, gains, p, return_debug=False):
    q = np.asarray(x["q"], dtype=np.float64).reshape(-1)
    w = np.asarray(x["w"], dtype=np.float64).reshape(-1)
    n = len(w)
    if n < 2:
        return (w.copy(), {}) if return_debug else w.copy()
    vw = interval_speed(q, w)
    dt = np.r_[0.0, np.diff(q)]
    d = combine_imu(x, gains)
    lag = int(p.get("lag", 1))
    sd_d, sw0, alpha, sb0, beta, lam = (float(p[k]) for k in PARAM_NAMES)
    miss_sd = float(p.get("miss_sd", 60.0))

    F = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    Hm = np.array([0.5, 0.5, 1.0])
    s = np.zeros(3)
    P = np.diag([1.0, 1.0, 1.0])
    xs_f, Ps_f, xs_p, Ps_p = [None] * n, [None] * n, [None] * n, [None] * n
    xs_f[0], Ps_f[0] = s.copy(), P.copy()
    emitted = np.zeros(n)  # current emitted bias-speed for each interval
    C = np.zeros(n)
    corr = 0.0
    bdbg = np.zeros(n)
    for k in range(1, n):
        j = k - 1  # interval whose IMU change arrives now
        if j >= 1:
            dj = d[j]
            miss = not np.isfinite(dj)
            ad = 0.0 if miss else abs(dj)
            Q = np.diag([0.0, (miss_sd if miss else sd_d) ** 2, (sb0 + beta * (ad if not miss else abs(vw[j] - vw[j - 1]))) ** 2])
            sp = F @ s + np.array([0.0, 0.0 if miss else dj, 0.0])
            Pp = F @ P @ F.T + Q
            xs_p[j], Ps_p[j] = sp.copy(), Pp.copy()
            R = (sw0 + alpha * ad) ** 2
            S = Hm @ Pp @ Hm + R
            K = Pp @ Hm / S
            s = sp + K * (vw[j] - Hm @ sp)
            P = Pp - np.outer(K, Hm @ Pp)
            rest = abs(vw[j]) < REST_V and abs(vw[j - 1]) < REST_V and (miss or ad < 5.0)
            if rest:
                for Hr in (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
                    Sr = Hr @ P @ Hr + 1.0
                    Kr = P @ Hr / Sr
                    s = s + Kr * (0.0 - Hr @ s)
                    P = P - np.outer(Kr, Hr @ P)
            P = 0.5 * (P + P.T)
            xs_f[j], Ps_f[j] = s.copy(), P.copy()
            # fixed-lag RTS over intervals j-lag..j
            xsm, Psm = s.copy(), P.copy()
            lo = max(1, j - lag)
            smooth = {j: (xsm, Psm)}
            for i in range(j - 1, lo - 1, -1):
                Pf, xf = Ps_f[i], xs_f[i]
                Pp1 = Ps_p[i + 1]
                G = Pf @ F.T @ np.linalg.pinv(Pp1)
                xsm = xf + G @ (xsm - xs_p[i + 1])
                Psm = Pf + G @ (Psm - Pp1) @ G.T
                smooth[i] = (xsm, Psm)
            for i in range(lo, j + 1):
                xi, Pi = smooth[i]
                b = xi[2]
                sd = float(np.sqrt(max(Pi[2, 2], 0.0)))
                be = np.sign(b) * max(0.0, abs(b) - lam * sd)
                corr += (be - emitted[i]) * dt[i]
                emitted[i] = be
            bdbg[j] = s[2]
        C[k] = corr
    pos = w - C
    pos[0] = w[0]
    if return_debug:
        return pos, dict(C=C, b=bdbg, emitted=emitted, d=d, vw=vw)
    return pos


def training_loss(items, gains, p, w_h=1.0):
    errs = {"healthy": [], "startup": [], "prestop": []}
    for it in items:
        x = it["x"]
        pos = run(x, gains, p)
        C = x["w"] - pos
        k = int(it["park_index"])
        A = float(np.asarray(it["target_offset"])[k])
        errs[it["family"]].append(abs(C[k] - A))
    return w_h * np.mean(errs["healthy"]) + np.mean(errs["startup"]) + np.mean(errs["prestop"])


def fit(training, lag=1, init=None, maxiter=400, verbose=False):
    from scipy.optimize import minimize

    gains = fit_gains(training)
    base = dict(DEFAULT)
    base["lag"] = lag
    if init:
        base.update(init)
    z0 = np.log([base[k] for k in PARAM_NAMES])

    def unpack(z):
        p = dict(base)
        p.update({k: float(np.exp(v)) for k, v in zip(PARAM_NAMES, z)})
        return p

    def obj(z):
        if np.any(np.abs(z) > 8):
            return 1e6
        return training_loss(training, gains, unpack(z))

    res = minimize(obj, z0, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-3))
    p = unpack(res.x)
    if verbose:
        print("fit", {k: round(v, 4) for k, v in p.items()}, "loss", round(float(res.fun), 3), "iters", res.nit)
    return dict(gains=gains, params=p, loss=float(res.fun))


def predict(x, cfg):
    return run(x, cfg["gains"], cfg["params"])
