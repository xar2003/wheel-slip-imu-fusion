# Architecture, Causal Signal Model, and Fail-Passive Estimation Guard (`PG-WIF + FP-Guard`)

## 1. Measurement System & Asynchronous Telemetry Model

The single-axis 1 m linear rail testbed integrates three independent measurement subsystems:
1. **Wheel Encoder (ES3 Servo Drive over Modbus RTU)**: High-resolution incremental encoder (`131,072 counts/rev`) sampled via polling transactions (`t_tx`, `t_rx` host monotonic timestamps on a 5 Hz release grid; transaction midpoint $s_k = (t_{\mathrm{tx},k} + t_{\mathrm{rx},k})/2$).
2. **Wireless Tri-IMU Array (ESP32-S3 over 2.4 GHz Wi-Fi)**: Three rigidly mounted 6-axis IMUs (hardware `CH1–CH3` mapped to software `ch0–ch2`, $\approx 100.0\text{--}100.3\,\mathrm{Hz}$/ch), calibrated offline for rail-axis projection, dimensional sensitivity (`1.15997`, `1.12562`, `1.15469 mm s^-2 count^-1`), and 20 ms inter-channel lag (`weights/calibration/tri_imu_axis_gain_calibration.json`), plus dimensionless $D_{\mathrm{dev}}$-fitted channel trims `(1.0339, 1.0621, 1.0420)`.
3. **Reference Atomic Laser Distance Sensor (SICK DL100 + Siemens S7-1200 G2)**: Used exclusively for offline stopping evaluation and static calibration — never fed into any online estimator.

### Atomic Ring-Buffer Laser Protocol (`src/wheel_slip_imu/hardware/daq_capture_atomic_laser.py`)

To eliminate torn reads between asynchronous PLC scan cycles and external polling (observed in `886 / 1,950 = 45.4%` legacy reads in `Exp-2`), the S7-1200 G2 maintains a 64-slot ring buffer guarded by matching 3-phase sequence tokens (`seq_start`, payload `{laser_mm, scan_counter, plc_utc_ns}`, `seq_end`). Across `Exp-3` and `Exp-4`, this protocol achieved **0 / 40,081** same-scan mismatches (`1,953` static + `37,309` primary motion + `819` retained first-attempt sensitivity capture), zero read retries, and zero stale-token flags.

---

## 2. Causal Transaction-Clock Alignment & `DABO` (`aligned_physics.py`, `fail_passive_interlock.py`)

Every estimator operates strictly on causal arrivals ($u_{c,\ell} \le q_k$) aligned to deduplicated wheel transaction intervals $[s_{p(k)}, s_k]$:
- **Exact ZOH Moments**: Velocity impulse $I_c$ and first displacement moment $J_c$ over consecutive deduplicated intervals form the 1-tick lag branch ($\rho \ge 0.55$, 25 ms freshness) and zero-lag direct branch.
- **Tightest-Pair Tri-IMU Consensus**: Among $\ge 2$ supported lag channels, the tightest agreeing pair $(i, j)$ provides consensus trust $\tau_k \in [0,1]$ and conservative signed agreement residual $r_k$ ($r_{\mathrm{eff},k} = \tau_k r_k$).
- **Multi-Span Kinematic Innovation ($m \in \{2, 3\}$)**: Local median-IMU velocity differences $r_{m,k}$ and rest-reset leaky levels $L_{m,k}$ ($\tau_{\mathrm{span}} = 1.0\,\mathrm{s}$).
- **Dynamically Anchored Bias Observer (`DABO`)**: A 3-regime causal velocity-bias observer that accumulates $r_{\mathrm{eff},k}$ during dynamic transients ($\tau_{\mathrm{dyn}} = 15.0\,\mathrm{s}$, quiet hold $0.25\,\mathrm{s}$), decays during quiet cruise ($\tau_{\mathrm{cruise}} = 0.2\,\mathrm{s}$), resets at verified rest, and latches off on moving lag dropout ($\mathcal{B}_k$). Converting $b_{\mathrm{anc},k}$ over the capped lag interval $\Delta t_{\mathrm{lag},k} = \min(h_e, 0.5\,\mathrm{s})$ gives the physical displacement increment $b_{\mathrm{disp},k} = b_{\mathrm{anc},k}\,\Delta t_{\mathrm{lag},k}$ (zero when no valid lag interval exists).
- **52-D Dual Causal Feature Tensors**: Signed kinematics $\mathbf{U}_k \in \mathbb{R}^{28}$ (`13` wheel + `8` innovation, including $U_{18} = \tau_k \bar{u}_{ij}/\mathrm{ref}$ + `4` multi-span + `3` `DABO`) and travel-reversal-invariant context $\mathbf{E}_k \in \mathbb{R}^{24}$.

---

## 3. Frozen Dual-Head Ensemble: `PG-WIF` (`models_frozen.py`, `weights/pg_wif/`)

`PG-WIF` is a 5-seed pure-NumPy ensemble (`seeds = 7, 11, 23, 31, 42`, serialized with calibration and wheel scale into a **115.7 kB** JSON bundle `weights/sidecar/pg_wif_fp_guard_bundle.json`) trained on `D_dev` (17 pre-realignment legs) and frozen before `Exp-4`:
- **Head A — Sign-Equivariant Odd/Even Residual MLP**: Projects $\widetilde{\mathbf{U}}_k$ ($28 \to 16$) and $\widetilde{\mathbf{E}}_k$ ($24 \to 16$) through anti-symmetric pathways $\mathbf{h}^\pm = \tanh(\pm\mathbf{u}_h + \mathbf{e}_h)$ to guarantee exact algebraic sign equivariance $f_A(-\mathbf{U}, \mathbf{E}) = -f_A(\mathbf{U}, \mathbf{E})$.
- **Head B — Physics-Gated `DABO` Bias Head**: Applies a learned squared-sigmoid confidence gate $g_{\mathrm{phys}}$ driven by $(E_{23}, \mathrm{snr}_{\mathrm{ep}}, E_{11})$ directly to $b_{\mathrm{disp},k}$ ($\alpha_{\mathrm{phys}} = 1.0$, omitting the wheel-displacement multiplier $\mathrm{scale}_k$ so lockup recovery persists when $\Delta w_k \to 0$).
- **Ensemble Average**: $\Delta c_{\mathrm{raw},k} = \frac{1}{5}\sum_{j=1}^{5} (\Delta c_{\mathrm{MLP},k}^{(j)} + \Delta c_{\mathrm{phys},k}^{(j)})$.

---

## 4. `FP-Guard` Pre-Publication Estimation Guard (`fail_passive_interlock.py`)

`FailPassiveInterlockWrapper` enforces **13 pre-publication quality contracts** grouped into four classes:
1. **Integrity & Boot (4)**: `BOOT_MISMATCH`, `CUTOFF_INVALID`, `WHEEL_INVALID`, `INGRESS_WATERMARK_UNAVAILABLE` (Bit 3).
2. **Clock-Shift Envelope (1)**: `CLOCK_SHIFT` ($|\Delta t_{\mathrm{shift}}| > 15.0\,\mathrm{ms}$, 50 ppm drift bound; `0 / 720` out-of-envelope breaches in `Exp-5`).
3. **Wireless Gap & Backlog (5)**: `< 2` fresh channels, sequence hole, `> 8%` slow frames (`> 200 ms` over 5 releases vs. `> 100 ms` over 1 release for fixed-spec), hard arrival age `> 350 ms` (vs. `> 600 ms`), or unknown timing (`0 / 360` Wi-Fi, `0 / 648` compound, and `0 / 1,728` blackout breaches in `Exp-5`).
4. **Tri-IMU Consensus (3)**: `< 2` eligible lag channels (exempting isolated rest repeats under proposed calibration), or two-channel lag/direct disagreement `> 16.0 mm/s`.

A **3-state stationary re-anchor FSM** (`ACTIVE` → `PASSIVE_LATCHED` → `ARMED_AT_ANCHOR` → `ACTIVE`) holds the accumulated correction zero-jump ($\Delta C_{\mathrm{emit},k} = 0$, $y_k = w_k - C_{\mathrm{last}}$, no catch-up; `NaN` on `WHEEL_INVALID`) whenever latched, accompanied by a 20-field verification receipt. Re-arming requires **5 consecutive clear stationary releases** with fresh wheel transactions, $|v_w| \le 1.0\,\mathrm{mm\,s^{-1}}$, $\ge 2$ eligible lag channels, and **$|\tilde{u}_{k,c}| \le 3.0\,\mathrm{mm\,s^{-1}}$ on every eligible channel**.
