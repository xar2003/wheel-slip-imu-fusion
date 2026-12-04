# Experimental Dataset Timeline & Provenance

To provide full transparency from initial sensor characterization to final prospective blind evaluation, all experimental data are organized chronologically across **8 stages** rather than compressed into a single opaque train/test split.

## Two-Tier Public Release Structure

- **Tier 1 — Inline in this GitHub Repository (`~34.6 MB` under `data/`, max file `0.57 MB`)**:
  Contains all preprocessed causal inputs required to reproduce every table, bootstrap confidence interval, scale sensitivity analysis, and ARM64 compute profile in the manuscript directly after `git clone`.
- **Tier 2 — Standalone Full Dataset Release (`Wheel_Slip_IMU_Fusion_Public_Dataset_v1`, `1,514` files, `312.16 MB`, `SHA256SUMS.json`)**:
  Contains all 8 chronological stages in full fidelity, including the `238.63 MB` lossless raw wire-log tarball (`ch27_live_20261204_bundle.tar.gz`), 10 overhead steel-tape macro verification photos, Ch.25 processed three-source metrology tables, and the Siemens TIA Portal V2 PLC reference project.

---

## Complete 8-Stage Chronological Timeline

| Stage | Standalone Dataset Folder | Inline in GitHub Repo? | Contents & Role in Study |
| :---: | :--- | :---: | :--- |
| **01** | `01_sensor_calibration_and_rail_geometry/` | Calibration JSON + rail geometry JSON (`weights/calibration/`, `data/ws4_scale_calibration/`) | Tri-IMU axis/gain/lag calibration (`tri_imu_calibration_F0.json`), post-realignment dual-limit rail geometry (`951.5 mm` hard span, symmetric stroke center `1790.95 mm`), and ES3 FW 1413 two-stage variable-speed braking probe. |
| **02** | `02_pre_calibration_dev_and_benchmark_B1_B2_B3/` | Causal `.npz` splits (`data/b1_b2_b3_pre_calibration/`) | Pre-calibration 54-leg laboratory dataset (`O01–O54` only: `B1` 17 training legs + `B2+B3` 35 prior benchmark legs) used to train and freeze `C3`, `C2`, `C2_wheel`, `AG5`, `P1/P2/P3`, and interlock thresholds prior to rail realignment. |
| **03** | `03_comms_and_measurement_characterization_ch25/` | 58,555-row Wi-Fi delay trace (`data/wireless_delay_trace/`) | Three-source measurement system characterization (ES3 Modbus RTU, PLC laser, ESP32 wireless tri-IMU) and the measured Wi-Fi delay sequence from the paired router relocation experiment used for realistic wireless red-team stress testing. |
| **04** | `04_independent_metrology_scale_calibration_ws4/` | Calibration & GUM JSON (`data/ws4_scale_calibration/ws4_scale_check_20261204.json`) | Independent physical scale calibration performed **before** motion acquisition using a JJG 4-2015 Class-II 5 m steel tape across 5 bidirectional groups / 10 static stops (`200 mm` & `600 mm`): laser-vs-tape slope `1.000316` (`+0.032%`), static wheel scale `50.04839 mm/rev`, `u_scale(600 mm) = 1.49 mm`, plus **10 overhead macro verification photos** (`G1_start.jpg`–`G5_end.jpg` in Tier 2). |
| **05** | `05_plc_v2_atomic_telemetry_acceptance_3x65s/` | Acceptance report (`data/ws4_scale_calibration/v2_static_check_report.json`) | Post-NTP Siemens S7-1200 G2 `LaserTelemetryV2` 64-slot ring-buffer 3-phase token-guard acceptance (`3 × 65 s` near/mid/far: `0 / 1,953` mismatches, `100%` completion, `31 ms` RTT) plus TIA Portal V2 source project (Tier 2). |
| **06** | `06_ch27_post_calibration_42leg_physical_dataset/` | Custody & QC tables (`results/custody_audit.json`, `results/leg_quality_table.csv`) | **Lossless raw post-calibration 42-leg physical dataset (`ch27_live_20261204_bundle.tar.gz`, `238.63 MB`, SHA-256 `192b6272...` in Tier 2)**: 36 formal full-factorial legs (`C27A01–C27B36`) + 6 real physical two-stage variable-speed legs (`C27S01–C27S06`: `HD±`, `HX±`, `HA±`, plus `C27S02_A1`), single `pi_boot` & `esp_boot`, `0 / 37,309` PLC V2 mismatches (`0 / 40,081` total). |
| **07** | `07_ch28_blind_evaluation_pack_and_results/` | **100% Included** (`data/ch28_blind_eval/`, `results/`) | 511 shuffled neutral causal blind replays (`R0001..R0511.npz`), 36 formal red-team handles (`RT01..RT36.npz`), unblinded ground-truth keys & laser anchors, and all authoritative published summary tables. |
| **08** | `08_pi4b_realtime_concurrent_sidecar/` | **100% Included** (`data/pi4b_realtime/`) | Real Raspberry Pi 4B ARM64 (`aarch64`, 1.8 GHz, pure NumPy) 5–200 Hz compute benchmark (`0.000e+00 mm` parity vs. x86_64) plus 2 bidirectional `200 mm @ 150 rpm` real concurrent hardware legs (`336` same-boot 5 Hz receipts). |

## Governance Note

- All personal workstation paths, usernames, private LAN IP addresses, and credentials have been sanitized prior to publication.
- Previously sealed pre-calibration holdout splits (`prospective/` / `O55–O90`) remain strictly excluded from all public code, datasets, and analyses.
