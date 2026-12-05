# Reproduction & Verification Guide (`Exp-4` – `Exp-7`)

All primary tables, all 16 paired round-trip cluster-bootstrap confidence intervals, both static scale sensitivity evaluations (independent Class-II steel-tape `50.03245 mm/rev` and preregistered static laser `50.04839 mm/rev`), and causal invariants can be reproduced deterministically on any standard CPU workstation using **only `numpy` and `pandas`** (zero PyTorch / zero GPU dependency; `scipy` is needed only for optional M3DGR quaternion scoring in `Exp-7`).

---

## 1. Environment Setup

```bash
git clone https://github.com/xar2003/wheel-slip-imu-fusion.git
cd wheel-slip-imu-fusion
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Single-threaded deterministic BLAS (`OMP_NUM_THREADS=1`, `MKL_THREADING_LAYER=SEQUENTIAL`) is enforced automatically inside all verification scripts.

## 2. Integrity, Privacy & Causal Unit Tests

```bash
python -B scripts/verify_repo_integrity.py
```

Verifies:
1. Repository hygiene (zero `__pycache__`, zero temporary files, zero files > 50 MB).
2. Governance & privacy boundaries (zero local workstation paths, private LAN IPs, credentials, or excluded holdout splits).
3. Unit tests (`tests/test_causal_invariants.py`): prefix causality (`0.0 mm` future-perturbation invariance), zero-IMU invariance/degeneration, `FP-Guard` 20-field receipt & fail-passive latch invariants, and `115.7 kB` sidecar bundle parity.

## 3. Reproducing `Exp-4` (Prospective Blind Post-Realignment Benchmark)

```bash
# Quick reproduction (7 headline models, ~1.5 min)
python -B scripts/reproduce_exp4_blind_benchmark.py

# Complete 17-model reproduction + all 16 paired bootstrap CIs + dual-scale sensitivity (~4.5 min)
python -B scripts/reproduce_exp4_blind_benchmark.py --all-17 --out reproduced_outputs/
```

Verifies:
- Maximum absolute discrepancy vs. `results/exp4_main_summary_table.csv` is **< 1e-11 mm** across every column (observed: `7.105e-15 mm`).
- Exact paired round-trip cluster-bootstrap 95% CIs (`5,000` draws, `seed = 83`) across all comparators (matching `results/exp4_bootstrap_paired_ci.csv`).
- **Dual-scale healthy sensitivity** on all 36 formal legs:
  - Independent Class-II steel-tape scale (`50.03245 mm/rev`): `PG-WIF + FP-Guard` = `0.1208 / 0.3034 mm`, `Wheel-Only` = `0.1173 / 0.3004 mm`.
  - Preregistered static laser scale (`50.04839 mm/rev`): `PG-WIF + FP-Guard` = `0.1272 / 0.4359 mm`, `Wheel-Only` = `0.1239 / 0.4369 mm`.

## 4. Reproducing `Exp-7` (M3DGR Cross-Platform Replay & 6-Axis Gravity Diagnostic)

Pre-sealed frozen predictions, 125-window scores, calibration JSONs, and summaries are included directly under `results/exp7_m3dgr/` for immediate audit. To re-run from extracted M3DGR sensor `.npz` files and official optical motion-capture `.txt` ground truth ([sjtuyinjie/M3DGR](https://github.com/sjtuyinjie/M3DGR)):

```bash
python -B scripts/exp7_m3dgr/01_run_frozen_m3dgr_replay.py --sensors-dir /path/to/m3dgr_sensors --out-dir reproduced_outputs/exp7
python -B scripts/exp7_m3dgr/02_score_m3dgr_blind.py --mocap-dir /path/to/m3dgr_mocap --pred-dir reproduced_outputs/exp7/sealed_predictions --out-dir reproduced_outputs/exp7
python -B scripts/exp7_m3dgr/03_test_6axis_gravity_front_end.py --sensors-dir /path/to/m3dgr_sensors --mocap-dir /path/to/m3dgr_mocap --out-dir reproduced_outputs/exp7
```

## 5. Published Result Tables & Audits

| Artifact | Path | Description |
| :--- | :--- | :--- |
| Main 17-Model Table (`Exp-4`) | `results/exp4_main_summary_table.csv` | Complete `H`, `S0`, `P0`, `S1–S6`, `P1–P5`, `300 rpm P1–P5`, `F_NT`, `F_all`, and `D_2stg` metrics (510 primary replays) |
| Full 16-Comparator Bootstrap (`Exp-4`) | `results/exp4_bootstrap_paired_ci.csv` | 18 pairings × 13 strata (all 11 external + 5 internal vs. `PG_WIF_FP_Guard`, 5,000 draws, `seed = 83`) |
| Dual-Scale Sensitivity (`Exp-3/4`) | `results/exp4_scale_sensitivity_tape.csv` | Frozen `50.13551` vs. static laser `50.04839` vs. independent steel-tape `50.03245 mm/rev` |
| Physical Two-Stage Breakdown (`Exp-4`) | `results/exp4_two_stage_6legs_summary.csv` | Per-leg breakdown of primary 6 `D_2stg` maneuvers plus sensitivity attempt `R0205` |
| Adversarial Stress Audit (`Exp-5`) | `results/exp5_stress_breach_audit.json`, `results/exp5_stress_summary.csv` | Full 26,136-run breakdown across 5 telemetry/fault suites |
| Custody & Seal Audit | `results/custody_audit.json`, `results/seal_and_spotcheck.json`, `results/exp4_verdict.json` | Boot IDs, Atomic Laser 0/40,081 mismatch proof, SHA-256 verification & spot checks |
| ARM64 & Live Sidecar (`Exp-6`) | `data/exp6_arm64_realtime_verification/` | 5–200 Hz Raspberry Pi 4B pure-NumPy benchmark & 336 concurrent live receipts |
| M3DGR Cross-Platform (`Exp-7`) | `results/exp7_m3dgr/` | Sealed frozen predictions (`Exp-7a` & `Exp-7b`), 125-window CSV, summaries & manifest |
