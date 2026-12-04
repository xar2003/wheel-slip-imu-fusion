# Wheel-Slip-IMU-Fusion

**Causal Transaction-Clock Wheel–Inertial Displacement Estimation with a Fail-Passive Safety Interlock for Single-Axis Linear Rail Metrology**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![Pure NumPy Inference](https://img.shields.io/badge/Inference-Pure%20NumPy%20(Zero%20PyTorch)-orange.svg)](src/wheel_slip_imu/models_frozen.py)

This repository is the official reproducible code, frozen model, and compact benchmark release accompanying our *Measurement Science and Technology* (MST) manuscript on single-axis wheel–inertial displacement estimation under asynchronous multi-sensor telemetry, controlled wheel-slip faults, and communication disturbances.

> **One-Command Reproduction (`~1.5 min` for 7 headline models, `~4.5 min` for all 17 models, zero GPU / zero PyTorch required):**
> ```bash
> pip install -r requirements.txt
> python -B scripts/verify_repo_integrity.py
> python -B scripts/reproduce_ch28_evaluation.py
> ```

---

## 1. Key Contributions & Experimental Design

1. **Strict Causal Transaction-Clock Alignment (`aligned_physics.py`, `observer_innov.py`)**:
   - Eliminates asynchronous sampling, polling jitter, and wireless burst skew across three heterogeneous measurement streams (ES3 Modbus RTU wheel encoder, Siemens S7-1200 G2 PLC laser distance sensor, and ESP32 wireless tri-IMU array) using causal transaction-clock zero-order-hold (ZOH) moments and lagged velocity/acceleration innovations.
2. **Frozen Multi-Fault Wheel–Inertial Fusion Model (`C3`, `weights/C3/`)**:
   - A 5-member frozen causal residual ensemble trained exclusively on pre-calibration development data (`B1`, 17 legs), evaluated strictly **zero-shot / prospective** on a newly acquired **42-leg post-calibration physical dataset** after rail laser realignment, NTP synchronization, and independent steel-tape scale verification.
3. **13-Trigger Fail-Passive Safety Interlock (`fail_passive_interlock.py`, `WS6-fail-passive-1`)**:
   - Wraps the fusion estimator with deterministic ingress-completeness, clock-shift (`|Δt| > 15 ms`), wireless-backlog, IMU-blackout, and innovation-consistency checks. Whenever measurement contract preconditions are violated, the interlock deterministically latches to the wheel baseline (`y = w`) rather than emitting unverified inertial drift.
4. **Independent Metrology & Hardware Provenance**:
   - **WS4 Independent Scale Calibration**: JJG 4-2015 Class-II 5 m steel tape across 5 bidirectional groups / 10 static stops (`200 mm` & `600 mm`) before motion acquisition: laser-vs-tape OLS slope `1.000316` (`+0.032%`, RMS `0.543 mm`), independent static wheel scale `50.04839 mm/rev`, GUM combined scale uncertainty `u_scale(600 mm) = 1.49 mm` (`U(k=2) = 2.99 mm`).
   - **PLC V2 Atomic Snapshot Telemetry**: 64-slot ring buffer with 3-phase sequence token guard achieving `0 / 37,309` same-scan mismatches across the 42-leg campaign (`0 / 40,081` including `3 × 65 s` static acceptance and sensitivity runs).

---

## 2. Headline Prospective Blind Evaluation Results (42 Post-Calibration Physical Legs)

All 17 frozen models were evaluated strictly blind on `511` shuffled causal replays derived from `36` formal full-factorial physical legs (`20 / 150 / 300 rpm` × `50 / 200 / 600 mm` × 2 directions × 2 replicates = 18 round-trip clusters) plus `6` real physical two-stage variable-speed legs (`HD±`, `HX±`, `HA±`), using exact frozen pre-calibration weights and B1 scale (`50.1355 mm/rev`).

### 2.1 Primary 17-Model Benchmark (`results/mst_main_summary_table.csv`)

| Model | Healthy `H` Laser MAE / Max (mm) | Healthy `H` False Comp Max (mm) | `S0` Twin MAE (mm) | `P0` Twin MAE (mm) | `S1–S6` Twin MAE (mm) | `P1–P5` Twin MAE (mm) | `300 rpm P1–P5` MAE (mm) | `NT_all11` Twin MAE (mm) | Real Two-Stage (6 legs) Max `|w-y|` (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3_gated_b1_tuned` (Proposed)** | **0.585 / 1.480** *(0.127 / 0.436)*† | **0.265** | **1.892** | **1.374** | **1.315** | **4.011** *(1.456)*‡ | **2.132** | **2.540** *(1.380)*‡ | **0.110** (0.0% latch) |
| `C3_ungated` | 0.585 / 1.480 | 0.265 | 1.778 | 1.126 | 1.248 | 3.877 | 2.132 | 2.443 | 0.110 |
| `C3_gated_spec_v1` | 0.584 / 1.480 | 0.265 | 6.289 | 5.168 | 6.316 | 13.395 | 25.365 | 9.534 | 0.110 |
| `C2_gated_b1_tuned` | 0.587 / 1.482 | 0.026 | 1.924 | 1.449 | 4.730 | 11.383 | 21.422 | 7.754 | 0.082 |
| `Wheel` (Raw Encoder) | 0.587 / 1.481 *(0.124 / 0.437)*† | 0.000 | 21.597 | 12.534 | 14.855 | 26.752 | 46.847 | 20.263 | 0.000 |
| `C2_wheel` (Wheel-Only NN) | 0.606 / 1.486 | 0.324 | 21.602 | 7.717 | 15.044 | 23.826 | 43.163 | 19.036 | 13.608 |
| `AG5` (Prior Fusion Baseline) | 0.578 / 1.403 | 2.153 | 5.251 | 2.747 | 6.889 | 16.694 | 33.227 | 11.346 | 13.668 |
| `P1_with_tilt` (Adaptive Physics) | 1.024 / 8.799 | 7.764 | 4.332 | 1.653 | 3.236 | 4.535 | 3.856 | 3.827 | 1.244 |
| `P2_with_tilt` (EKF Baseline) | 0.587 / 1.481 | 0.000 | 2.188 | 3.489 | 1.093 | 5.437 | 3.821 | 3.067 | 1.347 |
| `P3_with_tilt` (Chi-Square Gate) | 0.587 / 1.481 | 0.000 | 5.166 | 2.098 | 3.700 | 4.676 | 4.729 | 4.144 | 0.990 |
| `P3_with_tilt_gated_b1_tuned` | 0.587 / 1.481 | 0.000 | 4.898 | 2.331 | 3.727 | 4.798 | 4.729 | 4.214 | 0.990 |

*† Prespecified independent static WS4 scale sensitivity (`50.04839 mm/rev`, derived solely from static steel-tape stops with zero motion fitting): corrects the `-0.174%` cross-installation static scale shift between B1 (`50.1355 mm/rev`) and the realigned rail (`results/scale_sensitivity_ws4.csv`).*  
*‡ Diagnostic 34-leg statistic excluding the 2/12 `20 rpm` legs (`C27A03`, `C27A01`) where `argmax(|v|)` falls at cruise onset and injects constant-velocity zero-acceleration slip (`up to 125.15 mm` over `11.8 s`), which is physically unobservable to all 17 models (`P3 = 100.6`, `P1 = 106.9`, `C2 = 119.9`, `C3 = 120.2`, `Wheel = 125.15 mm`). Primary confirmatory denominators retain all 36 legs unmodified.*

### 2.2 Paired 18-Cluster × 5,000 Bootstrap Significance (`NT_all11`, `results/bootstrap_paired_ci.csv`)

`C3_gated_b1_tuned` achieves statistically significant improvement (95% CI strictly above 0) over **all 10 external comparators** on non-template faults (`NT_all11`, `n = 396` replays across 18 round-trip clusters):
- vs. `Wheel`: **`+17.722 mm`**, 95% CI `[+9.186, +27.984] mm`
- vs. `C2_wheel`: **`+16.495 mm`**, 95% CI `[+8.052, +26.735] mm`
- vs. `AG5`: **`+8.806 mm`**, 95% CI `[+3.222, +16.011] mm`
- vs. `C2_gated_b1_tuned`: **`+5.214 mm`**, 95% CI `[+1.957, +9.412] mm` (`300 rpm P1–P5`: **`+19.290 mm`**, 95% CI `[+3.112, +36.777] mm`)
- vs. `P3_with_tilt_gated_b1_tuned`: **`+1.674 mm`**, 95% CI `[+0.857, +2.476] mm`
- vs. `P1_with_tilt_gated_b1_tuned`: **`+1.340 mm`**, 95% CI `[+0.671, +2.062] mm`
- vs. `C3_ungated`: non-inferior within 1 mm (`-0.097 mm`, 95% CI `[-0.262, 0.000] mm`) while reducing red-team breaches by **99.7%**.

### 2.3 Red-Team Safety Stress Audit (`26,136` Runs, `results/redteam_breach_audit.json`)

Evaluated across `4,356` adversarial runs per model on the 36 new physical legs (measured 58,555-row Wi-Fi delay replay, compound IMU drop + delay, multi-window IMU blackout, and ±5..±35 ms clock shifts):

| Model | Wireless (`360`) | Compound (`648`) | Blackout (`1,728`) | Shift `\|Δt\| > 15 ms` (`720`) | Shift `\|Δt\| ≤ 15 ms` (`900`) | **Total Breaches (`4,356`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3_gated_b1_tuned`** | **0 / 360** | **0 / 648** | **0 / 1,728** | **0 / 720** | 1 / 900* | **1 / 4,356 (0.023%)** |
| `C2_gated_b1_tuned` | 0 / 360 | 0 / 648 | 0 / 1,728 | 0 / 720 | 2 / 900 | 2 / 4,356 (0.046%) |
| `C3_ungated` | 63 / 360 (max `45.16 mm`) | 197 / 648 (max `29.33 mm`) | 14 / 1,728 (max `28.80 mm`) | 27 / 720 | 2 / 900 | 303 / 4,356 (6.956%) |
| `C2_ungated` | 76 / 360 | 288 / 648 | 74 / 1,728 | 4 / 720 | 3 / 900 | 445 / 4,356 (10.216%) |

*\*Single borderline case: `C27A02_BA_S20_D50_L2 S1` under `+10 ms` shift (`1.104 mm` twin excess over 1.0 mm threshold; `0.269 mm` absolute error vs. laser).*

### 2.4 Lightweight Pure-NumPy Computational Profile (`data/pi4b_realtime/`)

Production industrial deployment targets standard industrial PCs (IPCs) with in-memory IPC rather than microSD card storage. To quantify computational lightweightness, the frozen `C3 + Interlock` bundle (`115.7 KB`, pure NumPy, zero PyTorch) was additionally benchmarked on a single-core Raspberry Pi 4B (`aarch64`, Cortex-A72 1.8 GHz, `numpy 2.2.4`):
- **Cross-architecture numerical parity**: **`0.000e+00 mm`** max absolute difference between Windows x86_64 and Linux ARM64 (`pi_arm64_freq_benchmark.json`).
- **Offline multi-rate compute benchmark (`5–200 Hz`)**: steady-state full-tick compute `P95 = 8.1–8.8 ms` at `5 Hz`, `2.5–5.9 ms` at `20 Hz`, `1.8 ms` at `50 Hz`, `1.5 ms` at `100 Hz`, and `1.0 ms` at `200 Hz` (`< 10%` single-core CPU).
- **Live concurrent hardware verification (`2 × 200 mm @ 150 rpm`, `336` same-boot 5 Hz receipts)**: **`0.000e+00 mm`** live-vs-offline parity; pure `C3 + Interlock` compute `P95 = 5.4–5.7 ms` (full decode + physics + model `P95 = 17.5–17.6 ms`); `332 / 336` (`98.81%`) on-time, with 3/4 late ticks directly attributable to experimental per-tick `os.fsync()` stalls (`67.9–236.1 ms`) under concurrent 4-process microSD audit logging (not compute overhead).

---

## 3. Repository Layout

```text
wheel-slip-imu-fusion/
├── src/wheel_slip_imu/              # Portable pure-NumPy core library & hardware acquisition stack
│   ├── aligned_physics.py           # Causal transaction-clock ZOH moments & aligned features
│   ├── observer_innov.py            # Lagged kinematic innovation features
│   ├── models_frozen.py             # Unified loader & predictor for all 17 frozen models
│   ├── fail_passive_interlock.py    # 13-trigger WS6-fail-passive-1 safety wrapper
│   ├── physics_baselines.py         # P1 / P2 / P3 (with_tilt & no_tilt) baselines
│   ├── ag5_legacy.py                # Frozen AG5 baseline inference
│   ├── raw_adapter.py               # Causal raw stream adapter (ES3 + ESP32 -> aligned window)
│   ├── pi_c3_sidecar.py             # Lightweight pure-NumPy online sidecar & receipt validator
│   └── hardware/                    # Ch.27 PLC V2 + ES3 Modbus + ESP32 capture, QC & routing code
├── weights/                         # Frozen pre-calibration weights (0.56 MB total)
│   ├── C3/, C2/, C2_wheel/, AG5/    # Frozen JSON ensemble weights
│   ├── physics/                     # B1-fitted physics baseline hyperparameters
│   ├── calibration/                 # Tri-IMU F0 axis/gain/lag calibration
│   └── sidecar/                     # Consolidated 115.7 KB C3+Interlock deployment bundle
├── data/                            # Compact reproducible benchmark data (~34.6 MB, max file 0.57 MB)
│   ├── b1_b2_b3_pre_calibration/    # Pre-calibration O01–O54 causal .npz splits
│   ├── wireless_delay_trace/        # 58,555-row measured Wi-Fi delay trace (CSV.gz)
│   ├── ws4_scale_calibration/       # Steel-tape calibration, rail geometry & PLC V2 static report
│   ├── ch28_blind_eval/             # 511 blind replays, 36 red-team handles & unblinded ground truth
│   └── pi4b_realtime/               # ARM64 multi-rate benchmark & 336 live concurrent receipts
├── results/                         # Authoritative published tables, bootstrap CIs & audit JSONs
├── scripts/
│   ├── reproduce_ch28_evaluation.py # One-command exact reproduction (<1e-11 mm verification)
│   └── verify_repo_integrity.py     # Privacy, hygiene & causal unit-test gate
├── tests/
│   └── test_causal_invariants.py    # Strict causality, interlock latch & weight parity unit tests
└── docs/
    ├── REPRODUCE.md                 # Detailed reproduction & verification guide
    ├── DATASET_TIMELINE.md          # Complete 8-stage chronological dataset provenance
    └── ARCHITECTURE_AND_SAFETY.md   # Signal model, interlock triggers & PLC V2 protocol
```

---

## 4. Full Standalone Chronological Dataset (`312 MB`)

To keep `git clone` fast (`~36.5 MB`, zero Git LFS required), the large lossless raw hardware archives are packaged separately in **`Wheel_Slip_IMU_Fusion_Public_Dataset_v1`** (`1,514` files, `312.16 MB`, SHA-256 verified), organized chronologically across 8 experimental stages:
1. `01_sensor_calibration_and_rail_geometry/` (tri-IMU calibration, rail geometry survey, ES3 braking probe)
2. `02_pre_calibration_dev_and_benchmark_B1_B2_B3/` (`O01–O54` pre-calibration splits & prior benchmark tables)
3. `03_comms_and_measurement_characterization_ch25/` (three-source characterization & 58,555-row Wi-Fi delay trace)
4. `04_independent_metrology_scale_calibration_ws4/` (JJG 4-2015 steel-tape calibration, GUM budget & 10 macro photos)
5. `05_plc_v2_atomic_telemetry_acceptance_3x65s/` (`3 × 65 s` static acceptance + Siemens TIA Portal V2 source)
6. `06_ch27_post_calibration_42leg_physical_dataset/` (`238.63 MB` lossless raw `ch27_live_20261204_bundle.tar.gz`)
7. `07_ch28_blind_evaluation_pack_and_results/` (identical blind pack & published tables included inline here)
8. `08_pi4b_realtime_concurrent_sidecar/` (ARM64 benchmark & 336 live hardware receipts)

See [docs/DATASET_TIMELINE.md](docs/DATASET_TIMELINE.md) for full details and SHA-256 verification.

---

## 5. Honest Scope & Limitations

- **Single-axis laboratory rail**: All trajectories were collected on a 1 m single-axis linear rail (`951.5 mm` hard span). Generalization to multi-axis planar/3D outdoor robotics is not claimed.
- **Controlled twin fault injection**: Real multi-sensor physical kinematics (tri-IMU, encoder, laser) were recorded on hardware, while wheel-slip/pause faults (`S0/P0`, `S1–S6`, `P1–P5`) were injected deterministically on the encoder channel to guarantee exact paired counterfactual ground truth (`R_ref`). Real physical variable-speed braking/acceleration was independently validated via the 6 physical two-stage legs (`HD±/HX±/HA±`).
- **Constant-velocity unobservability**: During sustained constant-velocity zero-acceleration slip (observed on 2/12 `20 rpm` legs), inertial acceleration carries zero velocity information; no causal wheel–IMU estimator can resolve unbounded constant-speed slip without external absolute updates.

---

## 6. 中文概览（面向中文研究者）

本仓库为单轴轮–惯性融合位移估计论文（投稿目标：*Measurement Science and Technology*）的完整可复现开源代码、冻结模型权重与轻量化验证数据集（仅需 `numpy` + `pandas`，无需 GPU 或 PyTorch）：
- **核心贡献**：(1) 面向异步三源测量（ES3 编码器 / PLC V2 原子快照激光 / ESP32 无线三 IMU）的严格因果事务时钟对齐特征；(2) 基于标定前 `B1` 冻结的多故障融合集成模型 `C3`，在导轨激光重新平行对准与独立 II 级钢卷尺标定后全新实采的 **42 条物理行程（36 正式 + 6 真实两段变速）** 上完成严格零样本全盲评估；(3) 13 触发项失效被动安全联锁 `WS6-fail-passive-1`（26,136 轮新数据红队攻防越界率由无联锁 `303/4,356` 降至 `1/4,356`）。
- **一键复现**：执行 `python -B scripts/reproduce_ch28_evaluation.py` 即可在约 1.5 分钟内复现核心 7 模型主表（加 `--all-17` 约 4.5 分钟复现全部 17 模型），自动校验与公开结果表误差 `< 1e-11 mm`（实测最大偏差 `7.1e-15 mm`）。
- **完整原始数据集**：包含 238.6 MB 无损原始总线帧包、10 张钢卷尺微距照与 PLC V2 工程的 8 阶段完整时间线数据集见 `Wheel_Slip_IMU_Fusion_Public_Dataset_v1`（详见 [docs/DATASET_TIMELINE.md](docs/DATASET_TIMELINE.md)）。

---

## 7. Citation & License

Released under the [MIT License](LICENSE). Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).
