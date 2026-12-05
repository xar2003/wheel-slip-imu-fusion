# Experimental Dataset Timeline & Provenance (`Exp-1`–`Exp-7`)

All laboratory experimental data are archived on Zenodo at **[doi:10.5281/zenodo.24855169](https://doi.org/10.5281/zenodo.24855169)** and organized chronologically across **9 stages** aligned with `Exp-1` through `Exp-7` (see [NOMENCLATURE.md](NOMENCLATURE.md)).

## Two-Tier Public Release Structure

- **Tier 1 — Inline in this GitHub Repository (~35 MB under `data/` & `results/`)**:
  Contains all preprocessed causal inputs, frozen weights, authoritative tables, and sealed `Exp-7` predictions required to verify every table, bootstrap confidence interval, dual-scale sensitivity analysis, and ARM64 compute profile immediately after `git clone`.
- **Tier 2 — Standalone Full Dataset Archive on Zenodo ([doi:10.5281/zenodo.24855169](https://doi.org/10.5281/zenodo.24855169))**:
  Contains all chronological stages in full fidelity, including the 238.63 MB lossless raw wire-log tarball, 10 overhead steel-tape graduation photographs, `Exp-2` processed three-source metrology tables, the Siemens TIA Portal Atomic Laser PLC source project, and the `Exp-7` M3DGR sealed cross-platform audit outputs.

---

## Chronological Experimental Timeline

| Stage | Experiment | Standalone Dataset Folder | Inline in GitHub Repo? | Contents & Metrological Role |
| :---: | :---: | :--- | :---: | :--- |
| **01** | `Exp-1` | `01_exp1_sensor_calibration_and_rail_geometry/` | Calibration JSONs (`weights/calibration/`) | Tri-IMU rail-axis/gain/lag calibration ($n=25{,}812$/ch), post-realignment dual-limit rail hard span ($951.5\,\mathrm{mm}$, center $1790.95\,\mathrm{mm}$), and ES3 JOG step feedback timing ($21.1/22.1\,\mathrm{ms}$). |
| **02** | `Exp-1` | `02_exp1_pre_realignment_dev_and_holdout_Ddev_Dpre/` | Causal `.npz` splits (`data/exp1_pre_realignment_dev_holdout/`) | Pre-realignment laboratory dataset (`D_dev` 17 training legs + `D_pre` 35 holdout legs, 385 non-template replays) used to train and freeze all 17 models and `FP-Guard` prior to rail realignment. |
| **03** | `Exp-2` | `03_exp2_async_telemetry_and_wireless_delay/` | 58,555-row Wi-Fi delay trace (`data/exp2_wireless_delay_trace/`) | Three-source static timing ($3\times 65\,\mathrm{s}$, legacy torn reads 886/1,950 = 45.4%) and measured Wi-Fi arrival-delay trace from paired router relocation used in `Exp-5`. |
| **04** | `Exp-3` | `04_exp3_static_steel_tape_scale_calibration/` | Calibration JSON (`data/exp3_scale_calibration_and_atomic_laser/static_steel_tape_calibration.json`) | Pre-motion static comparison against a 5 m JJG 4-2015 Class-II steel tape across 10 stops: laser-vs-tape OLS slope 1.000316 (RMS 0.543 mm), independent steel-tape wheel scale `50.03245 mm/rev`, static laser scale `50.04839 mm/rev`, JCGM 100:2008 RSS $U(k=2)=1.26\,\mathrm{mm}$ & G4 envelope $u=1.49\,\mathrm{mm}$ ($U_{95}=2.46\,\mathrm{mm}$), plus 10 overhead photographs (Tier 2). |
| **05** | `Exp-3` | `05_exp3_atomic_laser_telemetry_acceptance/` | Acceptance JSON (`data/exp3_scale_calibration_and_atomic_laser/atomic_laser_static_acceptance.json`) | Siemens S7-1200 G2 64-slot atomic laser ring-buffer static acceptance (`3 × 65 s`: `0 / 1,953` mismatches, zero retries) plus TIA Portal PLC source project (Tier 2). |
| **06** | `Exp-4` | `06_exp4_post_realignment_42leg_raw_dataset/` | Custody & QC tables (`results/custody_audit.json`, `results/leg_quality_table.csv`) | Lossless raw post-realignment physical dataset (`D_post`, 238.63 MB tarball in Tier 2): 36 formal legs (`32,455` polls) + 6 primary two-stage legs (`4,854` polls) + 1 retained first-attempt sensitivity capture (`819` polls) = `0 / 40,081` total atomic laser mismatches including static acceptance. |
| **07** | `Exp-4/5` | `07_exp4_exp5_blind_benchmark_and_stress_results/` | **100% Included** (`data/exp4_prospective_blind_benchmark/`, `results/`) | 510 primary + 1 sensitivity (`R0205`) = 511 shuffled blind replays (`R0001..R0511.npz`), 36 formal stress handles (`RT01..RT36.npz`), ground-truth anchors, full 16-comparator Bootstrap CIs, dual-scale sensitivity CSV, and 26,136-run `Exp-5` audit. |
| **08** | `Exp-6` | `08_exp6_arm64_parity_and_realtime_sidecar/` | **100% Included** (`data/exp6_arm64_realtime_verification/`) | Raspberry Pi 4B ARM64 single-threaded 5–200 Hz compute profile (`0.000 mm` endpoint parity vs. x86_64) plus 336 concurrent live 5 Hz 20-field receipts (`100%` compute compliance, `332/336` on-time publication). |
| **09** | `Exp-7` | `09_exp7_m3dgr_cross_platform_generalization/` | **100% Included** (`scripts/exp7_m3dgr/`, `results/exp7_m3dgr/`) | Cross-platform frozen M3DGR replay (`Exp-7a`) and 6-axis gravity-subtraction diagnostic (`Exp-7b`) scripts, calibration JSONs, 125-window CSV, summaries, and sealed frozen predictions (raw M3DGR bags are distributed by [sjtuyinjie/M3DGR](https://github.com/sjtuyinjie/M3DGR)). |

## Governance Note

- All personal workstation paths, usernames, private LAN IP addresses, and credentials have been sanitized prior to publication.
- Previously sealed pre-realignment holdout splits remain excluded from all public code, datasets, and analyses.
