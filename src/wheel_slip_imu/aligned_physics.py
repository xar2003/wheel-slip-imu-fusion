"""Causal acceleration moments on actual encoder intervals (seconds, mm)."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAG_FRESH_S = 0.025
LAG_SUPPORT_MIN = 0.55
DIRECT_GAP_EPS_S = 1e-8


def load_slot(slot, shift_ms=0):
    if shift_ms not in (-25, 0, 25):
        raise ValueError("shift_ms must be -25, 0 or 25")
    with np.load(HERE / "data" / f"{slot}.npz", allow_pickle=False) as z:
        x = {k: z[k] for k in z.files if not k.startswith(("-25_", "25_"))}
        if shift_ms:
            for key in ("map_lag_dv", "map_lag_support"):
                x[key] = z[f"{shift_ms}_{key}"]
    return x


def geometry(timing):
    q, s, h, arrival = (np.asarray(timing[key], dtype=float) for key in ("q_abs", "s", "h", "arrival"))
    ids = np.asarray(timing["observation_id"], dtype=np.int64)
    new = np.asarray(timing["new_obs"], dtype=bool)
    n = len(q)
    if (not n or any(a.shape != (n,) for a in (q, s, h, ids, new, arrival))
            or not np.all(np.isfinite(q)) or not np.all(np.diff(q) > 0)):
        raise ValueError("Invalid publication clock or array shape")
    obs = ids >= 0
    if np.any(obs & (~np.isfinite(s) | ~np.isfinite(arrival) | (s > arrival + 1e-9) | (arrival > q + 1e-9))):
        raise ValueError("A future or missing encoder transaction at release")
    # A's h requires two adjacent available releases. A repeated ID can still
    # serve as the starting endpoint of the next actual interval.
    ok = np.isfinite(h)
    if ok[0] or np.any(ok & ((h <= 0) | ~new | ~obs)):
        raise ValueError("Invalid finite transaction width")
    prev = np.full(n, -1, dtype=int)
    last_real = -1
    for k in range(n):
        if not obs[k]:
            last_real = -1
            continue
        if not new[k]:
            if last_real < 0 or ids[k] != ids[last_real] or s[k] != s[last_real]:
                raise ValueError("Inconsistent repeated transaction")
            continue
        if ok[k]:
            if last_real < 0 or ids[k] == ids[last_real] or abs(s[k] - s[last_real] - h[k]) > 2e-9:
                raise ValueError("Invalid predecessor for the encoder interval")
            prev[k] = last_real
        last_real = k
    lag_right = np.full(n, -1, dtype=int)
    lag_left = lag_right.copy()
    for k in range(1, n):
        e = k - 1
        p = prev[e]
        if p >= 0 and prev[p] >= 0:
            lag_right[k], lag_left[k] = e, p
    return dict(q_abs=q, s=s, h=h, interval_prev=prev, lag_left=lag_left, lag_right=lag_right)


def wheel_velocity(x):
    w = np.asarray(x["w"], dtype=float)
    h, prev = x["h"], x["interval_prev"]
    v = np.full(len(w), np.nan)
    ok = prev >= 0
    v[ok] = (w[ok] - w[prev[ok]]) / h[ok]
    return v


def prepare_bank(bank, first_release):
    """Retain the archived trimmed read-clock prefix bias and cadence convention."""
    if len(bank) != 3:
        raise ValueError("Three channels required")
    start = max(u[0] for m, u, a in bank)
    grid = start + np.arange(150) * 0.005
    if grid[-1] >= first_release:
        raise ValueError("Incomplete static prefix at first release")
    out, biases, direct_limits = [], [], []
    for m, u, a in bank:
        m, u, a = (np.asarray(values, dtype=float) for values in (m, u, a))
        if not (m.shape == u.shape == a.shape and m.ndim == 1 and np.isfinite([m, u, a]).all()
                and np.all(np.diff(m) >= 0) and np.all(np.diff(u) >= 0)):
            raise ValueError("Unordered or invalid frame bank")
        idx = np.searchsorted(u, grid, side="right") - 1
        if idx.min() < 0:
            raise ValueError("No quiet frame at start")
        bias = np.mean(np.sort(a[idx])[15:-15])
        prefix_dt = np.diff(u[u <= min(u[0] + 0.75, first_release)])
        positive = prefix_dt[prefix_dt > 0]
        if len(positive) < 30:
            raise ValueError("Insufficient initial cadence observations")
        out.append((m, u, a - bias))
        biases.append(bias)
        direct_limits.append(max(0.025, 3 * np.median(positive)))
    return out, np.array(biases), np.array(direct_limits)


def moments(m, a, cutoff, lo, hi, fresh_s):
    """Exact ZOH I,J and supported duration; prefix m[:cutoff] is available.

    Missing left context permits reporting coverage, but no full integral.
    At coincident mapped times the last available packet supplies the ZOH value.
    """
    t = m[:cutoff]
    left = np.searchsorted(t, lo, side="right") - 1
    end = np.searchsorted(t, hi, side="left")
    first = max(0, left)
    if end <= first:
        return np.nan, np.nan, 0.0, False
    frame = t[first:end]
    a_used = a[first:end]
    starts = np.maximum(lo, frame)
    ends = np.r_[frame[1:], hi]
    widths = ends - starts
    covered = float(np.sum(np.maximum(0.0, np.minimum(ends, frame + fresh_s) - starts)))
    if left < 0:
        return np.nan, np.nan, covered, False
    impulse = np.dot(a_used, widths)
    displacement = np.dot(a_used, widths * (hi - (starts + ends) / 2))
    has_new = np.searchsorted(t, hi, side="right") > np.searchsorted(t, lo, side="right")
    return impulse, displacement, covered, has_new


def direct_features(g, bank, direct_limits):
    q, s, h, prev = (g[k] for k in ("q_abs", "s", "h", "interval_prev"))
    shape = (len(q), 3)
    I, J = np.full(shape, np.nan), np.full(shape, np.nan)
    coverage = np.zeros(shape)
    for ch, (m, u, a) in enumerate(bank):
        cut = np.searchsorted(u, q, side="right")
        for k in np.flatnonzero(prev >= 0):
            p = prev[k]
            impulse, displacement, covered, fresh = moments(m, a, cut[k], s[p], s[k], direct_limits[ch])
            coverage[k, ch] = np.clip(covered / h[k], 0, 1)
            if fresh and covered >= h[k] - DIRECT_GAP_EPS_S:
                I[k, ch], J[k, ch] = impulse, displacement
    dv = np.full(shape, np.nan)
    pair = np.flatnonzero(prev >= 0)
    pair = pair[prev[prev[pair]] >= 0]
    p = prev[pair]
    dv[pair] = I[p] - J[p] / h[p, None] + J[pair] / h[pair, None]
    return dict(I=I, J=J, valid=np.isfinite(I) & np.isfinite(J), direct_support=coverage,
                direct_dv=dv, direct_valid=np.isfinite(dv))


def lag_features(g, bank, shift_ms=0):
    q, s, h, prev = (g[k] for k in ("q_abs", "s", "h", "interval_prev"))
    shape = (len(q), 3)
    dv, support = np.full(shape, np.nan), np.zeros(shape)
    for ch, (m, u, a) in enumerate(bank):
        measured = m + shift_ms / 1000
        cut = np.searchsorted(u, q, side="right")
        for k in np.flatnonzero(g["lag_right"] >= 0):
            p, e = g["lag_left"][k], g["lag_right"][k]
            I0, J0, c0, _ = moments(measured, a, cut[k], s[prev[p]], s[p], LAG_FRESH_S)
            _, J1, c1, _ = moments(measured, a, cut[k], s[p], s[e], LAG_FRESH_S)
            ratio = np.clip((c0 + c1) / (h[p] + h[e]), 0, 1)
            support[k, ch] = ratio
            if ratio >= LAG_SUPPORT_MIN and c0 > 0 and c1 > 0:
                dv[k, ch] = I0 - J0 / h[p] + J1 / h[e]
    return dict(map_lag_dv=dv, map_lag_support=support)


def span_innovation(x, gains, m):
    """Overlapping realized m-interval mean changes. Invalid r remains NaN."""
    if m not in (2, 3):
        raise ValueError("Released AG5 uses m=2 and m=3")
    v = wheel_velocity(x)
    prev, h = x["interval_prev"], x["h"]
    samples = np.asarray(x["map_lag_dv"]) * np.asarray(gains).reshape(1, 3)
    supported = np.isfinite(samples) & (x["map_lag_support"] >= LAG_SUPPORT_MIN)
    fused = np.full(len(v), np.nan)
    for j in np.flatnonzero(supported.sum(axis=1) >= 2):
        fused[j] = np.median(samples[j, supported[j]])
    r = np.full(len(v), np.nan)
    for k in np.flatnonzero(x["lag_right"] >= 0):
        e = x["lag_right"][k]
        chain = [e]
        for _ in range(m):
            if prev[chain[-1]] < 0:
                break
            chain.append(prev[chain[-1]])
        if len(chain) != m + 1:
            continue
        ix = np.asarray(chain[::-1])
        # Each d_j was actually emitted at q[j+1], including across repeats.
        d = fused[ix[1:] + 1]
        wheels = v[ix]
        if not (np.isfinite(d).all() and np.isfinite(wheels).all()):
            continue
        local = wheels - np.r_[0.0, np.cumsum(d)]
        dt = h[ix]
        r[k] = np.average(local[1:], weights=dt[1:]) - np.average(local[:-1], weights=dt[:-1])
    return r, np.isfinite(r)
