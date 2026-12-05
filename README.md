# Wheel-Slip-IMU-Fusion

**Physics-Guided Causal Wheel–Inertial Displacement Estimation (`PG-WIF`) with a Fail-Passive Estimation Guard (`FP-Guard`) under Asynchronous Telemetry and Wheel-Slip Faults**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![Pure NumPy Inference](https://img.shields.io/badge/Inference-Pure%20NumPy%20%28Zero%20PyTorch%29-orange.svg)](src/wheel_slip_imu/models_frozen.py)
[![Zenodo Dataset DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24855169-blue.svg)](https://doi.org/10.5281/zenodo.24855169)

Official reproducible code, frozen weights, and compact benchmark release accompanying our *Measurement Science and Technology* (MST) manuscript on causal wheel–inertial displacement estimation under asynchronous multi-sensor telemetry, wheel-slip faults, and communication disturbances.

- **Full Standalone Dataset (Zenodo)**: [doi:10.5281/zenodo.24855169](https://doi.org/10.5281/zenodo.24855169) (`Wheel_Slip_IMU_Fusion_Public_Dataset_v1`)
- **Canonical Glossary (`Exp-1`–`Exp-7`)**: [docs/NOMENCLATURE.md](docs/NOMENCLATURE.md)
- **External Mobile-Robot Benchmark (`Exp-7`)**: [M3DGR Dataset](https://github.com/sjtuyinjie/M3DGR)

> **One-Command Reproduction (~1.5 min for 7 headline models, ~4.5 min for all 17 models; zero GPU / zero PyTorch required):**
> ```bash
> pip install -r requirements.txt
> python -B scripts/verify_repo_integrity.py
> python -B scripts/reproduce_exp4_blind_benchmark.py
> ```

---

## 1. Key Contributions & Experimental System

1. **Causal Transaction-Clock Alignment & Dynamically Anchored Bias Observer (`aligned_physics.py`, `DABO`)**:
   - Integrates carriage accelerations over exact deduplicated encoder transaction intervals using causal zero-order-hold (ZOH) velocity impulses $I_c$ and first displacement moments $J_c$, tightest-pair tri-IMU consensus, multi-span kinematic innovations ($m \in \{2,3\}$), and a 3-regime Dynamically Anchored Bias Observer (`DABO`).
2. **Physics-Guided Dual-Head Wheel–Inertial Fusion (`PG-WIF`, `weights/pg_wif/`)**:
   - A 5-member frozen pure-NumPy causal ensemble combining a sign-equivariant odd/even residual MLP head (Head A) with a physics-gated `DABO` displacement-bias head (Head B, operating over lagged intervals even when locked-wheel increments vanish), trained on `D_dev` (17 pre-realignment legs) and evaluated zero-shot on `D_post` (42 post-realignment physical legs, `Exp-4`).
3. **13-Contract Fail-Passive Estimation Guard (`FP-Guard`, `fail_passive_interlock.py`)**:
   - Evaluates 13 pre-publication quality contracts across integrity/boot, clock-shift envelope ($|\Delta t| > 15\,\mathrm{ms}$), wireless gap/backlog, and tri-IMU consensus, driving a 3-state stationary re-anchor FSM (requiring 5 consecutive clear releases with fresh wheel transactions, $|v_w| \le 1.0\,\mathrm{mm\,s^{-1}}$, $\ge 2$ eligible lag channels, and $|\tilde{u}_{k,c}| \le 3.0\,\mathrm{mm\,s^{-1}}$ on every eligible channel). Under any violation, `FP-Guard` holds the last accepted correction zero-jump ($y_k = w_k - C_{\mathrm{last}}$, no catch-up).
4. **Independent Metrology & Atomic Ring-Buffer Laser Telemetry (`Exp-3`)**:
   - **Dual-Scale Static Calibration**: Overhead photographic comparison against a 5 m JJG 4-2015 Class-II-marked steel tape across 5 bidirectional groups / 10 static stops ($\pm 200$ and $\pm 600\,\mathrm{mm}$): laser-vs-tape OLS slope $1.000316$ ($+0.032\%$, RMS $0.543\,\mathrm{mm}$, max $1.125\,\mathrm{mm}$), independent steel-tape wheel scale **$50.03245\,\mathrm{mm\,rev^{-1}}$** ($-0.206\%$ vs. frozen $50.13551\,\mathrm{mm\,rev^{-1}}$), and preregistered static laser wheel scale **$50.04839\,\mathrm{mm\,rev^{-1}}$** ($-0.174\%$).
   - **JCGM 100:2008 Uncertainty at $600\,\mathrm{mm}$**: Component-wise RSS combined uncertainty $u_c = 0.629\,\mathrm{mm}$ ($0.105\%$), expanded $U(k=2) = 1.26\,\mathrm{mm}$ ($0.210\%$); worst-case long-span (`G4`, $602\,\mathrm{mm}$) conservative rectangular envelope $b_{\max} = 0.4313\%$ ($a = 2.588\,\mathrm{mm}$), $u_{\mathrm{rect}} = 1.49\,\mathrm{mm}$ ($0.249\%$), central 95% interval $U_{95} = 2.46\,\mathrm{mm}$ ($0.410\%$).
   - **Atomic Ring-Buffer Laser Telemetry**: 64-slot 3-phase sequence-token ring buffer achieving **0 / 40,081** same-scan mismatches (1,953 static + 37,309 primary motion across 42 legs + 819 retained first-attempt sensitivity capture), zero PLC read retries, and zero stale-token flags.

---

## 2. Verified Experimental Results (`Exp-4` – `Exp-7`)

### 2.1 `Exp-4`: Prospective Blind Post-Realignment Benchmark (`D_post`, 42 Primary Physical Legs)

All 17 frozen models (1 proposed + 5 internal variants + **11 external comparators**) were evaluated blind on **510 primary replays** (36 formal healthy legs $H$ + 6 physical two-stage legs $D_{\mathrm{2stg}}$ + 72 template faults $S_0, P_0$ + 396 unseen non-template faults $F_{\mathrm{NT}}$) plus 1 retained first-attempt two-stage sensitivity replay (`R0205`, 0.385 s plateau vs. 0.400 s eligibility threshold; 511 total replays sealed in custody). Full results are in `results/exp4_main_summary_table.csv`.

| Model | $H$ Laser MAE / Max (mm) | $H$ Max FC (mm) | $S_0$ (36) | $P_0$ (36) | $S_1$–$S_6$ (216) | $P_1$–$P_5$ (180) | 300 rpm $P_1$–$P_5$ (60) | $F_{\mathrm{NT}}$ (396) | $F_{\mathrm{all}}$ (468) | $D_{\mathrm{2stg}}$ Max FC (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PG-WIF + FP-Guard` (Proposed)** | **0.585 / 1.480** *(0.121 / 0.303 tape; 0.127 / 0.436 laser)*† | **0.265** | **1.892** | **1.374** | **1.315** | **4.011** *(1.456)*‡ | **2.132** | **2.540** *(1.380)*‡ | **2.401** | **0.110** (0.0% latch) |
| `PG-WIF` (no guard) | 0.585 / 1.480 | 0.265 | 1.778 | 1.126 | 1.248 | 3.877 | 2.132 | 2.443 | 2.290 | 0.110 |
| `PG-WIF + FP-Guard` (fixed-spec) | 0.584 / 1.480 | 0.265 | 6.289 | 5.168 | 6.316 | 13.395 | 25.365 | 9.534 | 8.948 | 0.110 |
| `OE-WIF + FP-Guard` | 0.587 / 1.482 | 0.026 | 1.924 | 1.449 | 4.730 | 11.383 | 21.422 | 7.754 | 6.821 | 0.082 |
| `Wheel-Only` | 0.587 / 1.481 *(0.117 / 0.300 tape; 0.124 / 0.437 laser)*† | 0.000 | 21.597 | 12.534 | 14.855 | 26.752 | 46.847 | 20.263 | 19.771 | 0.000 |
| `Wheel-MLP` | 0.606 / 1.486 | 0.324 | 21.602 | 7.717 | 15.044 | 23.826 | 43.163 | 19.036 | 18.362 | 13.608 |
| `Sync-WIF` | 0.578 / 1.403 | 2.153 | 5.251 | 2.747 | 6.889 | 16.694 | 33.227 | 11.346 | 10.216 | 13.668 |
| `CF-DZ (Tilt)` | 1.024 / 8.799 | 7.764 | 4.332 | 1.653 | 3.236 | 4.535 | 3.856 | 3.827 | 3.698 | 1.244 |
| `ESKF-ZUPT (Tilt)` | 0.587 / 1.481 | 0.000 | 2.188 | 3.489 | 1.093 | 5.437 | 3.821 | 3.067 | 3.032 | 1.347 |
| `FDI-Bridge (Tilt)` | 0.587 / 1.481 | 0.000 | 5.166 | 2.098 | 3.700 | 4.676 | 4.729 | 4.144 | 4.065 | 0.990 |
| `CF-DZ (No-Tilt)` | 0.630 / 2.474 | 1.976 | 3.046 | 1.509 | 1.804 | 4.779 | 4.804 | 3.156 | 3.021 | 5.249 |
| `ESKF-ZUPT (No-Tilt)` | 0.587 / 1.481 | 0.000 | 2.106 | 4.223 | 1.069 | 6.299 | 5.484 | 3.446 | 3.403 | 1.294 |
| `FDI-Bridge (No-Tilt)` | 0.587 / 1.481 | 0.000 | 4.453 | 1.543 | 3.162 | 3.548 | 2.506 | 3.338 | 3.285 | 0.000 |
| `CF-DZ (Tilt) + FP-Guard` | 1.024 / 8.799 | 7.764 | 4.344 | 1.991 | 3.245 | 4.642 | 3.856 | 3.880 | 3.770 | 1.244 |
| `FDI-Bridge (Tilt) + FP-Guard` | 0.587 / 1.481 | 0.000 | 4.898 | 2.331 | 3.727 | 4.798 | 4.729 | 4.214 | 4.122 | 0.990 |

- † **Dual-Scale Healthy Calibration Sensitivity (`results/exp4_scale_sensitivity_tape.csv`)**: Replacing the frozen development scale (`50.13551 mm/rev`) with the **independent Class-II steel-tape scale** (`50.03245 mm/rev`, −0.206%) cuts `PG-WIF + FP-Guard` healthy MAE by **79.3%** (`0.585 → 0.121 mm`) and single-leg max error by **79.5%** (`1.480 → 0.303 mm`), while the preregistered **static laser scale** (`50.04839 mm/rev`, −0.174%) yields `0.127 / 0.436 mm`. Pooled fault MAE remains nearly invariant (`2.401 / 2.410 / 2.408 mm`).
- ‡ **34-Leg Dynamically Observable Diagnostic**: Across the 34 dynamically observable legs (excluding two 20 rpm constant-velocity lockup legs where axial acceleration vanishes: 125.15 mm over 11.82 s on the 200 mm leg and 26.37 mm over 2.72 s on the 50 mm leg), `PG-WIF + FP-Guard` achieves **$1.380\,\mathrm{mm}$** $F_{\mathrm{NT}}$ MAE and **$1.456\,\mathrm{mm}$** $P_1\text{--}P_5$ MAE.

### 2.2 Complete 16-Comparator Paired Cluster-Bootstrap 95% CIs (`results/exp4_bootstrap_paired_ci.csv`)

`PG-WIF + FP-Guard` outperforms **all 11 / 11 external comparators** with strictly positive lower 95% paired round-trip cluster-bootstrap bounds (`5,000` draws, `seed = 83`) across **all three fault strata** ($F_{\mathrm{NT}}$, 300 rpm $P_1$–$P_5$, and $F_{\mathrm{all}}$):
- vs. `Wheel-Only`: **+17.722 mm** `[+9.186, +27.984]` (−87.5%)
- vs. `Wheel-MLP`: **+16.495 mm** `[+8.052, +26.735]` (−86.7%)
- vs. `Sync-WIF`: **+8.806 mm** `[+3.222, +16.011]` (−77.6%)
- vs. `OE-WIF + FP-Guard`: **+5.214 mm** `[+1.957, +9.412]` (300 rpm $P_1$–$P_5$: **+19.290 mm** `[+3.112, +36.777]`, −90.0%)
- vs. `FDI-Bridge (Tilt) + FP-Guard`: **+1.674 mm** `[+0.857, +2.476]`
- vs. `CF-DZ (Tilt) + FP-Guard`: **+1.340 mm** `[+0.671, +2.062]`
- vs. `ESKF-ZUPT (No-Tilt)`: **+0.906 mm** `[+0.644, +1.190]`
- vs. `FDI-Bridge (No-Tilt)`: **+0.797 mm** `[+0.197, +1.393]`
- vs. `CF-DZ (No-Tilt)`: **+0.616 mm** `[+0.019, +1.243]`
- vs. `ESKF-ZUPT (Tilt)`: **+0.527 mm** `[+0.163, +0.867]` (300 rpm $P_1$–$P_5$: **+1.689 mm** `[+0.506, +3.215]`)
- vs. `PG-WIF` (no guard): non-inferior within 1 mm (`−0.097 mm` `[−0.262, 0.000]`) while eliminating **99.7%** of telemetry stress breaches.

### 2.3 `Exp-5`: Adversarial Telemetry & Fault Stress Audit (26,136 Runs, `results/exp5_stress_breach_audit.json`)

| Variant | Wi-Fi Delay (360) | Compound (648) | IMU Blackout (1,728) | Shift > 15 ms (720) | Shift ≤ 15 ms (900) | Total Breaches (4,356) | Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PG-WIF + FP-Guard`** | **0** | **0** | **0** | **0** | 1* | **1** | **0.023%** |
| `PG-WIF + FP-Guard` (fixed-spec) | 0 | 0 | 0 | 0 | 1 | 1 | 0.023% |
| `OE-WIF + FP-Guard` | 0 | 0 | 0 | 0 | 2 | 2 | 0.046% |
| `OE-WIF + FP-Guard` (fixed-spec) | 0 | 0 | 0 | 0 | 2 | 2 | 0.046% |
| `PG-WIF` (no guard) | 63 (max 45.16 mm FC) | 197 (max 29.33 mm ex.) | 14 (max 28.80 mm ex.) | 27 (max 4.72 mm FC) | 2 | 303 | 6.956% |
| `OE-WIF` (no guard) | 76 | 296 | 66 | 4 | 3 | 445 | 10.216% |

*\*Single in-envelope case (`20 rpm, 50 mm` reverse leg, $S_1$, +10 ms shift): peak twin excess 1.104 mm; parked laser error 4.047 mm vs. 3.779 mm for Wheel-Only (+0.268 mm excess over uncompensated wheel error). Across all four severe suites: **0 / 3,456 (0.000%)** breaches, zero blocked outputs across 4,752 blackout ticks, zero recovery reversals.*

### 2.4 `Exp-6`: Embedded ARM64 Parity & Live Concurrent Sidecar (`data/exp6_arm64_realtime_verification/`)

Benchmarked on Raspberry Pi 4B Rev 1.5 (`aarch64`, Cortex-A72 1.8 GHz, Debian 13.7, Python 3.13.5, NumPy 2.2.4, single-threaded BLAS; **115.7 kB** pure-NumPy model & calibration bundle `weights/sidecar/pg_wif_fp_guard_bundle.json`):
- **Cross-architecture & live parity**: `0.000 mm` endpoint difference between x86_64 and ARM64; `0.000 mm` tick-by-tick difference across all 336 live-vs-offline releases.
- **Unpaced multi-rate compute (5–200 Hz)**: full-compute P95 = `8.73–8.94 ms` (5 Hz), `4.65–4.71 ms` (20 Hz), `2.02–2.35 ms` (50 Hz), `1.38–1.39 ms` (100 Hz), `1.12 ms` (200 Hz) (`4.4%–22.4%` period share); pure-model P95 peaks at `2.104 ms`.
- **Live 5 Hz verification (336 receipts)**: **100% (336/336)** compute deadline compliance (`full P95 17.50–17.63 ms`, `<9%` of 200 ms period; `pure P95 5.37–5.69 ms`); `332 / 336 (98.81%)` on-time publication, with the 4 late receipts isolated to experimental microSD logger storage intervals (`67.9 ms` at POS tick 147; `236.1 ms` at NEG tick 157 cascading to tick 158) and NEG tick-0 cold initialization (`254.6 ms` E2E).

### 2.5 `Exp-7`: Cross-Platform Domain Boundary on Public M3DGR Mobile-Robot Sequences (`scripts/exp7_m3dgr/`, `results/exp7_m3dgr/`)

Across 5 public M3DGR wheeled-robot sequences (`125` non-overlapping 5 s mocap windows, `3,288` 5 Hz releases):
- **`PG-WIF + FP-Guard` fail-passive protection**: **0.00 mm** degradation across all **87 / 87** wheel-accurate windows (wheel error $\le 50\,\mathrm{mm}$) and **0 / 3,288** backlog flags under Livox Avia's real ROS delivery delay (P95 `101.4–119.1 ms`, max `119.8–136.8 ms`), versus **2,668 / 3,288 (81.1%)** backlog flags for fixed-spec thresholds.
- **Short-horizon transfer (`OE-WIF`, no guard)**: improves 5 s MAE on 4/5 sequences and P95 on 5/5 (`Wheel-float02` P95 `1196.6 mm`; high-error sharp-turn windows `−44.0%` on `Sha-turn01` and `−23.0%` on `Sha-turn02`).
- **Causal 6-axis gravity subtraction (`Exp-7b`)**: collapses unguarded `PG-WIF` MAE **8.3×** on `Wheel-float01` (`9,565.5 → 1,151.0 mm`), **13.7×** on `Wheel-float02` (`6,015.9 → 438.3 mm`, cutting 6 high-error wheel-float windows **−31.4%**, `1,039.6 → 712.9 mm`, improving 5/6 windows), and **2.1×** on `Varying-illu02` (`1,322.8 → 633.7 mm`), while isolating gyro-bias + centripetal ($\omega_z v_x$) + lever-arm rotational acceleration on sharp turns as the exact specification for 3-D `DABO`.

---

## 3. Repository Layout

```text
wheel-slip-imu-fusion/
├── src/wheel_slip_imu/                     # Portable pure-NumPy core library & DAQ stack
│   ├── nomenclature.py                     # Canonical names & legacy alias resolver
│   ├── aligned_physics.py                  # Causal transaction-clock ZOH moments & features
│   ├── observer_innov.py                   # Multi-span kinematic innovation features
│   ├── observer_kf.py                      # Causal Kalman helper for Sync-WIF baseline
│   ├── models_frozen.py                    # Unified loader & predictor for all 17 frozen models
│   ├── fail_passive_interlock.py           # 13-contract FP-Guard & IncrementalC2C3Engine
│   ├── physics_baselines.py                # CF-DZ / ESKF-ZUPT / FDI-Bridge (Tilt & No-Tilt)
│   ├── sync_wif_baseline.py                # Legacy Sync-WIF baseline inference
│   ├── raw_adapter.py                      # Causal raw stream adapter (ES3 + ESP32)
│   ├── realtime_sidecar.py                 # Lightweight pure-NumPy online sidecar & validator
│   └── hardware/                           # Atomic Laser + ES3 Modbus + ESP32 DAQ stack
├── weights/                                # Frozen D_dev weights (0.56 MB total)
│   ├── pg_wif/, oe_wif/, wheel_mlp/, sync_wif/
│   ├── physics/                            # dev_fitted_physics_baselines.json
│   ├── calibration/                        # tri_imu_axis_gain_calibration.json
│   └── sidecar/                            # Consolidated 115.7 kB pg_wif_fp_guard_bundle.json
├── data/                                   # Compact reproducible benchmark data (~34.6 MB)
│   ├── exp1_pre_realignment_dev_holdout/
│   ├── exp2_wireless_delay_trace/
│   ├── exp3_scale_calibration_and_atomic_laser/
│   ├── exp4_prospective_blind_benchmark/
│   └── exp6_arm64_realtime_verification/
├── results/                                # Authoritative Exp-4, Exp-5 & Exp-7 audit outputs
│   ├── exp4_main_summary_table.csv         # 17 frozen models x 510 primary replays
│   ├── exp4_bootstrap_paired_ci.csv        # Complete 16-comparator x 13-stratum paired CIs
│   ├── exp4_scale_sensitivity_tape.csv     # Dual-scale (steel-tape 50.03245 & laser 50.04839)
│   ├── exp5_stress_breach_audit.json       # Complete 26,136-run stress audit
│   └── exp7_m3dgr/                         # Sanitized M3DGR summaries, 125-window CSV & sealed preds
├── scripts/
│   ├── reproduce_exp4_blind_benchmark.py   # One-command Exp-4 + dual-scale + bootstrap reproduction
│   ├── verify_repo_integrity.py            # Privacy, hygiene & causal unit-test gate
│   └── exp7_m3dgr/                         # Portable Exp-7a & Exp-7b M3DGR replay/scoring scripts
├── tests/
│   └── test_causal_invariants.py           # Prefix causality, FP-Guard latch & bundle parity tests
└── docs/
    ├── NOMENCLATURE.md                     # Canonical naming specification & traceability map
    ├── REPRODUCE.md                        # Detailed reproduction guide (Exp-4 through Exp-7)
    ├── DATASET_TIMELINE.md                 # Complete chronological dataset provenance & Zenodo DOI
    └── ARCHITECTURE_AND_SAFETY.md          # Signal model, PG-WIF, DABO, FP-Guard & Atomic Laser
```

---

## 4. Citation & License

- **Dataset Archive (Zenodo)**: [doi:10.5281/zenodo.24855169](https://doi.org/10.5281/zenodo.24855169)
- **License**: Released under the [MIT License](LICENSE). Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).
