"""AG4x: AG4 (frozen recipe copied verbatim from grid54_temporal_20261202/antigravity/candidate.py,
sha256 AA678472...) with switchable development options:
  SEED      : weight-init seed (AG4 = 42)
  SPAN      : () for AG4 features; e.g. (2, 3) appends span-matched innovation features
              (odd: r_m, leaky level b_m, normalized by v_ref; even: |r_m|/v_ref, |b_m|/v_ref)
  SPAN_TAU  : leaky time constant for b_m [s]
Everything else (losses, epochs, output head, integration) is unchanged unless stated.
"""
import numpy as np

H_UNITS = 16
SEED = 42
EPOCHS = 320
T_ACTIVE_POST = 0.75
V_MOVE_MIN = 3.0
SPAN = ()
SPAN_TAU = 1.0
DROP_OLD_INNOV = False


def _n_extra():
    return 2 * len(SPAN), 2 * len(SPAN)


def _span_features(x, gains, n):
    from .observer_innov import features as innov_features
    q = np.asarray(x['q'], dtype=np.float64).reshape(-1)
    Uo = np.zeros((n, 2 * len(SPAN)))
    Eo = np.zeros((n, 2 * len(SPAN)))
    if not SPAN:
        return Uo, Eo
    vw = _compute_vw(q, np.asarray(x['w'], dtype=np.float64).reshape(-1))
    for i, m in enumerate(SPAN):
        _, _, r, vm = innov_features(x, gains, m)
        b = 0.0
        for k in range(1, n):
            h = q[k - 1] - q[k - 2] if k >= 2 else 0.0
            lo = max(0, k - 5)
            v_ref = max(10.0, float(np.max(np.abs(vw[lo:k + 1]))))
            if abs(vw[k]) < 1.0 and abs(vw[k - 1]) < 1.0:
                b = 0.0
            else:
                b = float(np.exp(-max(h, 0.0) / SPAN_TAU)) * b + r[k]
            Uo[k, 2 * i] = r[k] / v_ref
            Uo[k, 2 * i + 1] = b / v_ref
            Eo[k, 2 * i] = abs(r[k]) / v_ref
            Eo[k, 2 * i + 1] = abs(b) / v_ref
    return Uo, Eo


def _compute_vw(q, w):
    n = len(w)
    vw = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        dt = float(q[k] - q[k - 1])
        if np.isfinite(dt) and dt > 1e-6:
            dw = float(w[k] - w[k - 1])
            if np.isfinite(dw):
                vw[k] = dw / dt
    return vw


def _fit_channel_gains(training):
    gains = [1.0, 1.0, 1.0]
    support_legs = [0, 0, 0]
    healthy = [c for c in training if c.get('family') == 'healthy']
    for ch in range(3):
        leg_meds = []
        for case in healthy:
            x = case['x']
            dv_raw = x.get('map_lag_dv')
            sup_raw = x.get('map_lag_support')
            if dv_raw is None or sup_raw is None:
                continue
            q = np.asarray(x['q'], dtype=np.float64).reshape(-1)
            w = np.asarray(x['w'], dtype=np.float64).reshape(-1)
            dv = np.asarray(dv_raw, dtype=np.float64)
            sup = np.asarray(sup_raw, dtype=np.float64)
            n = len(w)
            if n < 4 or len(q) != n or dv.shape != (n, 3) or sup.shape != (n, 3):
                continue
            vw = _compute_vw(q, w)
            ratios = []
            for k in range(3, n):
                sc = float(sup[k, ch])
                dc = float(dv[k, ch])
                dvw = float(vw[k - 1] - vw[k - 2])
                if not (np.isfinite(sc) and np.isfinite(dc) and np.isfinite(dvw)):
                    continue
                if sc >= 0.75 and abs(dvw) >= 8.0 and abs(dc) >= 4.0 and dvw * dc > 0.0:
                    r = dvw / dc
                    if 0.5 <= r <= 1.8:
                        ratios.append(r)
            if len(ratios) >= 2:
                leg_meds.append(float(np.median(ratios)))
        support_legs[ch] = len(leg_meds)
        if len(leg_meds) >= 3:
            gains[ch] = float(np.clip(np.median(leg_meds), 0.75, 1.35))
    return gains, support_legs


def _tightest_pair(cal, weights):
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


def _extract_features(x, gains, use_imu):
    q = np.asarray(x['q'], dtype=np.float64).reshape(-1)
    w = np.asarray(x['w'], dtype=np.float64).reshape(-1)
    n = len(w)
    d_u = 21 if use_imu else 13
    d_e = 17 if use_imu else 10
    U = np.zeros((n, d_u), dtype=np.float64)
    E = np.zeros((n, d_e), dtype=np.float64)
    active = np.zeros(n, dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    sup_env = np.ones(n, dtype=np.float64) if not use_imu else np.zeros(n, dtype=np.float64)
    if n < 2 or len(q) != n:
        return U, E, active, scale, sup_env, False

    dv_arr = None
    sup_arr = None
    I_arr = None
    val_arr = None
    has_lag = False
    has_dir = False
    if use_imu:
        dv_raw = x.get('map_lag_dv')
        sup_raw = x.get('map_lag_support')
        if dv_raw is not None and sup_raw is not None:
            dv_tmp = np.asarray(dv_raw, dtype=np.float64)
            sup_tmp = np.asarray(sup_raw, dtype=np.float64)
            if dv_tmp.shape == (n, 3) and sup_tmp.shape == (n, 3):
                dv_arr, sup_arr = dv_tmp, sup_tmp
                has_lag = True
        I_raw = x.get('I')
        val_raw = x.get('valid')
        if I_raw is not None and val_raw is not None:
            I_tmp = np.asarray(I_raw, dtype=np.float64)
            val_tmp = np.asarray(val_raw, dtype=bool)
            if I_tmp.shape == (n, 3) and val_tmp.shape == (n, 3):
                I_arr, val_arr = I_tmp, val_tmp
                has_dir = True
        if not has_lag:
            return U, E, active, scale, sup_env, False

    vw = np.zeros(n, dtype=np.float64)
    r_norm_arr = np.zeros(n, dtype=np.float64)
    z_snr_arr = np.zeros(n, dtype=np.float64)
    trust_arr = np.zeros(n, dtype=np.float64)
    has_moved = False
    t_move_start = float(q[0]) if np.isfinite(q[0]) else 0.0
    last_move_q = t_move_start
    s_leaky = 0.0

    for k in range(1, n):
        qk = float(q[k])
        qprev = float(q[k - 1])
        dt_raw = qk - qprev if (np.isfinite(qk) and np.isfinite(qprev)) else 0.0
        dt_safe = dt_raw if dt_raw > 1e-6 else 0.0
        dw_k = float(w[k] - w[k - 1]) if (np.isfinite(w[k]) and np.isfinite(w[k - 1])) else 0.0
        vw[k] = (dw_k / dt_safe) if dt_safe > 0.0 else 0.0

        if abs(vw[k]) >= V_MOVE_MIN:
            if not has_moved:
                has_moved = True
                t_move_start = qk if np.isfinite(qk) else 0.0
            last_move_q = qk if np.isfinite(qk) else last_move_q

        t_since_start = max(0.0, qk - t_move_start) if (has_moved and np.isfinite(qk)) else 0.0
        t_since_move = max(0.0, qk - last_move_q) if (has_moved and np.isfinite(qk)) else 10.0
        act_k = 1.0 if (has_moved and t_since_move <= T_ACTIVE_POST) else 0.0
        active[k] = act_k

        lo_w = 0 if k < 5 else k - 5
        v_win_max = 0.0
        for j in range(lo_w, k + 1):
            av = abs(vw[j])
            if av > v_win_max:
                v_win_max = av
        v_ref = v_win_max if v_win_max > 10.0 else 10.0
        dt_cap = dt_safe if dt_safe < 0.5 else 0.5
        scale[k] = max(abs(dw_k), v_win_max * dt_cap)

        v0 = vw[k]
        v1 = vw[k - 1]
        v2 = vw[k - 2] if k >= 2 else 0.0
        v3 = vw[k - 3] if k >= 3 else 0.0
        v4 = vw[k - 4] if k >= 4 else 0.0
        v5 = vw[k - 5] if k >= 5 else 0.0

        U[k, 0] = v0 / v_ref
        U[k, 1] = v1 / v_ref
        U[k, 2] = v2 / v_ref
        U[k, 3] = v3 / v_ref
        U[k, 4] = v4 / v_ref
        U[k, 5] = v5 / v_ref
        U[k, 6] = (v0 - v1) / v_ref
        U[k, 7] = (v1 - v2) / v_ref
        U[k, 8] = (v2 - v3) / v_ref
        U[k, 9] = (v0 - 0.25 * (v1 + v2 + v3 + v4)) / v_ref
        U[k, 10] = (v1 - 0.25 * (v2 + v3 + v4 + v5)) / v_ref
        U[k, 11] = float(np.tanh(v0 / 80.0))
        U[k, 12] = float(np.tanh(v1 / 80.0))

        E[k, 0] = float(np.log1p(v_win_max / 20.0) / 3.0)
        E[k, 1] = abs(v0) / v_ref
        E[k, 2] = abs(v1) / v_ref
        E[k, 3] = abs(v2) / v_ref
        E[k, 4] = abs(v0 - v1) / v_ref
        E[k, 5] = abs(v1 - v2) / v_ref
        E[k, 6] = min(t_since_start, 3.0) / 3.0
        E[k, 7] = min(t_since_move, 1.0)
        E[k, 8] = float(np.clip(dt_cap / 0.2 - 1.0, -1.0, 2.0))
        E[k, 9] = 1.0 if (has_moved and abs(v0) < V_MOVE_MIN) else 0.0

        if use_imu:
            trust_k = 0.0
            r_cons = 0.0
            dv_imu_norm = 0.0
            if k >= 3:
                dvw_lag = v1 - v2
                v_min_lag = min(abs(v1), abs(v2))
                cal = {}
                wts = {}
                for c in range(3):
                    sc = float(sup_arr[k, c])
                    dc = float(dv_arr[k, c])
                    if np.isfinite(sc) and sc >= 0.55 and np.isfinite(dc):
                        cal[c] = float(gains[c]) * dc
                        wts[c] = sc
                if len(cal) >= 2:
                    i, j = _tightest_pair(cal, wts)
                    dv_i, dv_j = cal[i], cal[j]
                    spr = abs(dv_i - dv_j)
                    dv_imu = 0.5 * (dv_i + dv_j)
                    w_sup = float(np.clip((min(wts[i], wts[j]) - 0.55) / 0.35, 0.0, 1.0))
                    w_spr = 1.0 / (1.0 + (spr / (5.0 + 0.25 * abs(dv_imu))) ** 2)
                    trust_k = w_sup * w_spr
                    r_i, r_j = dvw_lag - dv_i, dvw_lag - dv_j
                    if r_i * r_j > 0.0:
                        r_cons = min(abs(r_i), abs(r_j)) * (1.0 if r_i > 0.0 else -1.0)
                    b_ref = 3.0 + 0.20 * abs(dv_imu) + 0.04 * v_min_lag
                    r_norm_arr[k] = trust_k * r_cons / v_ref
                    z_snr_arr[k] = trust_k * float(np.tanh(r_cons / (2.5 * b_ref)))
                    trust_arr[k] = trust_k
                    dv_imu_norm = trust_k * dv_imu / v_ref
            if act_k > 0.0:
                s_leaky = float(np.exp(-dt_cap / 1.0)) * s_leaky + trust_k * r_cons
            else:
                s_leaky = 0.0

            dir_trust = 0.0
            r_dir_norm = 0.0
            if has_dir and k >= 2:
                dvw_cur = v0 - v1
                dcal = {}
                dwts = {}
                for c in range(3):
                    if val_arr[k, c] and val_arr[k - 1, c]:
                        ic0, ic1 = float(I_arr[k, c]), float(I_arr[k - 1, c])
                        if np.isfinite(ic0) and np.isfinite(ic1):
                            dcal[c] = 0.5 * float(gains[c]) * (ic0 + ic1)
                            dwts[c] = 1.0
                if len(dcal) >= 2:
                    i, j = _tightest_pair(dcal, dwts)
                    dv_i, dv_j = dcal[i], dcal[j]
                    dspr = abs(dv_i - dv_j)
                    dv_d = 0.5 * (dv_i + dv_j)
                    dir_trust = 1.0 / (1.0 + (dspr / (5.0 + 0.25 * abs(dv_d))) ** 2)
                    ri, rj = dvw_cur - dv_i, dvw_cur - dv_j
                    if ri * rj > 0.0:
                        rd = min(abs(ri), abs(rj)) * (1.0 if ri > 0.0 else -1.0)
                        r_dir_norm = dir_trust * rd / v_ref

            lo_i = 0 if k < 3 else k - 3
            mean_tr = 0.25 * float(np.sum(trust_arr[lo_i : k + 1]))
            max_snr = float(np.max(np.abs(z_snr_arr[lo_i : k + 1])))
            clean_w = mean_tr * max(0.0, 1.0 - max_snr)
            sup_env[k] = min(1.0, max(trust_k, mean_tr) / 0.15)

            U[k, 13] = r_norm_arr[k]
            U[k, 14] = r_norm_arr[k - 1]
            U[k, 15] = r_norm_arr[k - 2] if k >= 2 else 0.0
            U[k, 16] = z_snr_arr[k]
            U[k, 17] = z_snr_arr[k - 1]
            U[k, 18] = dv_imu_norm
            U[k, 19] = float(np.tanh(s_leaky / v_ref))
            U[k, 20] = r_dir_norm
            E[k, 10] = trust_k
            E[k, 11] = mean_tr
            E[k, 12] = abs(r_norm_arr[k])
            E[k, 13] = abs(z_snr_arr[k])
            E[k, 14] = max_snr
            E[k, 15] = clean_w
            E[k, 16] = dir_trust

    U = np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)
    E = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)
    if use_imu and SPAN:
        Uo, Eo = _span_features(x, gains, n)
        if DROP_OLD_INNOV:
            U[:, [13, 14, 15, 16, 17, 19, 20]] = 0.0
            E[:, [12, 13, 14]] = 0.0
        U = np.concatenate([U, np.nan_to_num(Uo)], axis=1)
        E = np.concatenate([E, np.nan_to_num(Eo)], axis=1)
    return U, E, active, scale, sup_env, True




def _predict_mlp(x, config, use_imu):
    w = np.asarray(x['w'], dtype=np.float64).reshape(-1)
    n = len(w)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([float(w[0])], dtype=np.float64)
    if not config:
        return w.copy()
    gains = config.get('channel_gains', [1.0, 1.0, 1.0])
    if len(gains) != 3:
        gains = [1.0, 1.0, 1.0]
    U, E, act, sc, senv, ok = _extract_features(x, gains, use_imu)
    if not ok:
        return w.copy()

    u_scale = np.asarray(config['u_scale'], dtype=np.float64)
    e_mean = np.asarray(config['e_mean'], dtype=np.float64)
    e_scale = np.asarray(config['e_scale'], dtype=np.float64)
    W_u = np.asarray(config['W_u'], dtype=np.float64)
    W_e = np.asarray(config['W_e'], dtype=np.float64)
    b_h = np.asarray(config['b_h'], dtype=np.float64)
    w_mag = np.asarray(config['w_mag'], dtype=np.float64)
    w_gate = np.asarray(config['w_gate'], dtype=np.float64)
    b_gate = float(config['b_gate'])

    un = np.clip(U / u_scale, -6.0, 6.0)
    en = np.clip((E - e_mean) / e_scale, -6.0, 6.0)
    uu = un @ W_u
    eu = en @ W_e + b_h
    hp = np.tanh(uu + eu)
    hm = np.tanh(-uu + eu)
    h_odd = 0.5 * (hp - hm)
    h_even = 0.5 * (hp + hm)
    mag = 2.5 * np.tanh((h_odd @ w_mag) / 2.5)
    z_g = np.clip(h_even @ w_gate + b_gate, -30.0, 30.0)
    gate = (1.0 / (1.0 + np.exp(-z_g))) ** 2
    dc = act * sc * senv * gate * mag
    dc = np.nan_to_num(dc, nan=0.0, posinf=0.0, neginf=0.0)

    pos = np.empty(n, dtype=np.float64)
    pos[0] = float(w[0])
    corr = 0.0
    for k in range(1, n):
        corr += float(dc[k])
        pos[k] = float(w[k]) - corr
    return pos


def _fit_disabled(training):
    cfg = _train_mlp(training, use_imu=True)
    cfg['span'] = list(SPAN)
    cfg['span_tau'] = SPAN_TAU
    cfg['drop_old'] = DROP_OLD_INNOV
    cfg['seed'] = SEED
    return cfg


def predict(x, config):
    global SPAN, SPAN_TAU, DROP_OLD_INNOV
    old = (SPAN, SPAN_TAU, DROP_OLD_INNOV)
    SPAN = tuple(config.get('span', ()))
    SPAN_TAU = float(config.get('span_tau', 1.0))
    DROP_OLD_INNOV = bool(config.get('drop_old', False))
    try:
        return _predict_mlp(x, config, use_imu=True)
    finally:
        SPAN, SPAN_TAU, DROP_OLD_INNOV = old


def _fit_wheel_disabled(training):
    return _train_mlp(training, use_imu=False)


def predict_wheel(x, config):
    return _predict_mlp(x, config, use_imu=False)

def predict_ag5_members(x, members):
    """Exact pure-NumPy inference for frozen 5-member legacy regular-grid AG5 ensemble."""
    global SPAN, SPAN_TAU, DROP_OLD_INNOV
    old = (SPAN, SPAN_TAU, DROP_OLD_INNOV)
    try:
        out = []
        for cfg in members:
            SPAN = tuple(cfg.get("span", (2, 3)))
            SPAN_TAU = float(cfg.get("span_tau", 1.0))
            DROP_OLD_INNOV = bool(cfg.get("drop_old", False))
            out.append(predict(x, cfg))
        return np.stack(out, axis=0)
    finally:
        SPAN, SPAN_TAU, DROP_OLD_INNOV = old
