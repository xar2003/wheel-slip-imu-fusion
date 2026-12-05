# Canonical Academic Nomenclature & Legacy Traceability

This document is the authoritative naming specification used across the *Measurement Science and Technology* (MST) manuscript, vector figures, this public code repository, the Zenodo dataset archive ([doi:10.5281/zenodo.24855169](https://doi.org/10.5281/zenodo.24855169)), and the cross-platform M3DGR evaluation (`Exp-7`).

All internal laboratory development identifiers have been replaced with standardized scholarly terminology. The legacy traceability columns below exist solely for exact archival cross-referencing against immutable pre-release hardware records.

---

## 1. Models & Ablation Variants (17 Frozen Models = 1 Proposed + 5 Internal + 11 External)

| Canonical Paper Name | Code / CSV Key | Category | Description | Legacy Archive ID |
| :--- | :--- | :--- | :--- | :--- |
| **`PG-WIF + FP-Guard`** *(Proposed)* | `PG_WIF_FP_Guard` | Proposed | Physics-Guided Dual-Head Wheel–Inertial Fusion + $D_{\mathrm{dev}}$-Calibrated Fail-Passive Estimation Guard | `C3_gated_b1_tuned` |
| `PG-WIF` (no guard) | `PG_WIF_Ungated` | Internal Ablation | Proposed dual-head estimator without outer fail-passive guard | `C3_ungated` |
| `PG-WIF + FP-Guard` (fixed-spec) | `PG_WIF_FP_Guard_Strict` | Internal Ablation | Proposed estimator with uncalibrated fixed-spec thresholds | `C3_gated_spec_v1` |
| `OE-WIF + FP-Guard` | `OE_WIF_FP_Guard` | Internal Ablation | Independently trained 46-D single-head residual estimator + `FP-Guard` | `C2_gated_b1_tuned` |
| `OE-WIF` (no guard) | `OE_WIF_Ungated` | Internal Ablation | 46-D single-head residual estimator without outer guard | `C2_ungated` |
| `OE-WIF + FP-Guard` (fixed-spec) | `OE_WIF_FP_Guard_Strict` | Internal Ablation | 46-D single-head estimator with uncalibrated fixed-spec thresholds | `C2_gated_spec_v1` |
| `Wheel-Only` | `Wheel_Only` | External (Wheel/Legacy) | Raw wheel-encoder odometry (zero inertial compensation) | `Wheel` |
| `Wheel-MLP` | `Wheel_MLP` | External (Wheel/Legacy) | Causal wheel-only residual MLP (zero IMU inputs) | `C2_wheel` |
| `Sync-WIF` | `Sync_WIF` | External (Wheel/Legacy) | Legacy WIF baseline operating on the nominal release grid | `AG5` |
| `CF-DZ (Tilt)` | `CF_DZ_Tilt` | External (Classical Physics) | Accel/decel-gated complementary filter with Garrote dead-zone shrinkage + spatial-residual correction | `P1_with_tilt` |
| `ESKF-ZUPT (Tilt)` | `ESKF_ZUPT_Tilt` | External (Classical Physics) | Transaction-clock Error-State Kalman Filter with decoupled Schmidt–Kalman ZUPT + spatial-residual correction | `P2_with_tilt` |
| `FDI-Bridge (Tilt)` | `FDI_Bridge_Tilt` | External (Classical Physics) | 3-channel CFAR Fault Detection & Isolation + shadow-anchored bridging + spatial-residual correction | `P3_with_tilt` |
| `CF-DZ (No-Tilt)` | `CF_DZ_NoTilt` | External (Classical Physics) | Complementary filter with dead-zone shrinkage (without spatial-residual correction) | `P1_no_tilt` |
| `ESKF-ZUPT (No-Tilt)` | `ESKF_ZUPT_NoTilt` | External (Classical Physics) | Error-State Kalman Filter with ZUPT (without spatial-residual correction) | `P2_no_tilt` |
| `FDI-Bridge (No-Tilt)` | `FDI_Bridge_NoTilt` | External (Classical Physics) | Multi-channel FDI + inertial bridging (without spatial-residual correction) | `P3_no_tilt` |
| `CF-DZ (Tilt) + FP-Guard` | `CF_DZ_Tilt_FP_Guard` | External (Classical Physics) | Complementary filter wrapped by `FP-Guard` | `P1_with_tilt_gated_b1_tuned` |
| `FDI-Bridge (Tilt) + FP-Guard` | `FDI_Bridge_Tilt_FP_Guard` | External (Classical Physics) | Multi-channel FDI bridge wrapped by `FP-Guard` | `P3_with_tilt_gated_b1_tuned` |

---

## 2. Experimental Series (`Exp-1` through `Exp-7`)

| Canonical Experiment ID | Title | Metrological Scope |
| :--- | :--- | :--- |
| **`Exp-1`** | **Tri-IMU Calibration & Pre-Realignment Assessment** | Tri-IMU rail-axis/gain/lag calibration ($n=25{,}812$/ch), post-realignment rail hard-span survey ($951.5\,\mathrm{mm}$), JOG step feedback timing ($21.1/22.1\,\mathrm{ms}$), and pre-realignment development ($D_{\mathrm{dev}}$, 17 legs) / holdout ($D_{\mathrm{pre}}$, 35 legs, 385 replays). |
| **`Exp-2`** | **Asynchronous Telemetry & Wireless Delay Characterization** | Three-source static timing ($3 \times 65\,\mathrm{s}$, 1,950 polls, 175,929 IMU frames; legacy PLC torn reads 886/1,950 = 45.4%) and 58,555-frame measured Wi-Fi delay trace (P50 10.43, P95 147.34, Max 543.76 ms). |
| **`Exp-3`** | **Dual-Scale Static Calibration, GUM Budget & Atomic Laser Acceptance** | Field comparison against a 5 m JJG 4-2015 Class-II steel tape across 10 static stops: independent steel-tape scale $50.03245\,\mathrm{mm\,rev^{-1}}$ and static laser scale $50.04839\,\mathrm{mm\,rev^{-1}}$; JCGM 100:2008 RSS $U(k=2)=1.26\,\mathrm{mm}$ and G4 rectangular envelope $u=1.49\,\mathrm{mm}$ ($U_{95}=2.46\,\mathrm{mm}$); 64-slot atomic laser ring buffer (0 / 40,081 mismatches). |
| **`Exp-4`** | **Prospective Blind Post-Realignment Benchmark (`D_post`)** | Zero-shot blind evaluation of all 17 frozen models on 42 primary physical legs (36 formal + 6 two-stage $D_{\mathrm{2stg}}$ = 510 primary replays, plus 1 retained first-attempt sensitivity replay `R0205` = 511 sealed) with full 16-comparator paired cluster bootstrap. |
| **`Exp-5`** | **Adversarial Telemetry & Fault Stress Audit (`26,136` Runs)** | 4,356 stress runs per configuration across Wi-Fi delay, compound disturbance, IMU blackout, and out-/in-envelope clock shifts ($|\Delta t| > 15$ and $\le 15\,\mathrm{ms}$). |
| **`Exp-6`** | **ARM64 Cross-Architecture Parity & Live Sidecar Verification** | Single-threaded Raspberry Pi 4B pure-NumPy 5–200 Hz compute profile (`115.7 kB` bundle), `0.000 mm` x86_64/ARM64 endpoint parity, and 336 concurrent live 5 Hz receipts (`100%` compute compliance, `332/336` on-time publication). |
| **`Exp-7`** | **Cross-Platform Domain Boundary on M3DGR** | Zero-retraining cross-platform replay on 5 public M3DGR mobile-robot sequences (`125` 5 s mocap windows, `3,288` releases) plus causal 6-axis gravity-subtraction diagnostic (`Exp-7b`). |

---

## 3. Core Modules & Evaluation Strata

| Canonical Term | Symbol / Key | Meaning |
| :--- | :--- | :--- |
| Development Training Set | `D_dev` | 17 pre-realignment legs used to fit and freeze all models, channel trims, and `FP-Guard` parameters |
| Pre-Realignment Holdout Set | `D_pre` | 35 pre-realignment benchmark legs (385 non-template replays) |
| Post-Realignment Blind Set | `D_post` | 42 primary post-realignment physical legs (36 formal + 6 two-stage) + 1 sensitivity attempt (`R0205`) |
| Physical Two-Stage Maneuvers | `D_2stg` | 6 primary physical variable-speed legs (`HD±`, `HX±`, `HA±`) with no injected wheel fault |
| Dynamically Anchored Bias Observer | `DABO` | 3-regime dynamic/cruise/rest causal velocity-bias observer inside `PG-WIF` |
| Fail-Passive Estimation Guard | `FP-Guard` | 13-contract pre-publication guard + 3-state stationary re-anchor FSM + 20-field receipt |
| Atomic Ring-Buffer Laser Telemetry | `Atomic Laser` | S7-1200 G2 64-slot 3-phase sequence-token atomic laser acquisition protocol |
| Non-Template / All Faults | `F_NT` (396) / `F_all` (468) | Unseen spin ($S_1$–$S_6$) & lockup ($P_1$–$P_5$) profiles / full 13-profile fault suite including $S_0, P_0$ |
