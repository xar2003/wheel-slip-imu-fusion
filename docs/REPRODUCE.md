# Reproduction & Verification Guide

All tables, paired bootstrap confidence intervals, independent static scale sensitivity metrics, and causal invariants reported in the manuscript can be reproduced deterministically on any standard CPU workstation using **only `numpy` and `pandas`** (zero PyTorch / zero GPU dependency).

## 1. Environment Setup

```bash
git clone https://github.com/xar2003/wheel-slip-imu-fusion.git
cd wheel-slip-imu-fusion
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For strict deterministic floating-point parity across x86_64 and ARM64 platforms, run with single-threaded BLAS (`OMP_NUM_THREADS=1`, `MKL_THREADING_LAYER=SEQUENTIAL`, already enforced inside the scripts).

## 2. Integrity, Privacy & Causal Unit Tests

Run the pre-release integrity verifier and unit test suite:

```bash
python -B scripts/verify_repo_integrity.py
```

This checks:
1. Repository hygiene (zero `__pycache__`, zero temporary files, zero files > 50 MB).
2. Governance & privacy boundaries (zero workstation paths, private LAN IPs, credentials, or excluded holdout splits).
3. Unit tests (`tests/test_causal_invariants.py`):
   - **Strict prefix causality**: perturbing inputs for `t > t0` produces bit-identical (`0.0 mm` diff) outputs for all `t <= t0` in both `C3_gated_b1_tuned` and `C3_ungated`.
   - **Interlock fail-passive guarantee**: out-of-envelope clock shifts (`|Δt| > 15 ms`) and sensor blackouts force deterministic latching to wheel output (`y == w`).
   - **Sidecar bundle parity**: `weights/sidecar/c3_frozen_bundle.json` matches the 5-member `weights/C3/C3_*.json` ensemble to machine precision.

## 3. Reproducing the Ch.28 Prospective Blind Evaluation

### 3.1 Quick Reproduction (7 Headline Models, ~1.5 min)

```bash
python -B scripts/reproduce_ch28_evaluation.py
```

Evaluates `C3_gated_b1_tuned`, `C3_ungated`, `C3_gated_spec_v1`, `C2_gated_b1_tuned`, `Wheel`, `C2_wheel`, and `AG5` on all `511` shuffled blind replays (`data/ch28_blind_eval/blind_inputs/replays/R0001..R0511.npz`) and asserts:
- Maximum absolute discrepancy against `results/mst_main_summary_table.csv` is **`< 1e-11 mm`** across every column.
- Exact 18-round-trip-cluster × 5,000 paired bootstrap 95% confidence intervals (`seed = 83`).
- Prespecified independent static WS4 scale sensitivity (`50.04839 mm/rev`, zero motion fitting): `Wheel = 0.1239 / 0.4369 mm`, `C3_gated_b1_tuned = 0.1272 / 0.4359 mm`.

### 3.2 Full 17-Model Reproduction (~4.5 min)

```bash
python -B scripts/reproduce_ch28_evaluation.py --all-17 --out reproduced_outputs/
```

Reproduces all 17 frozen models (including `P1/P2/P3` with and without tilt and gated variants `P1_with_tilt_gated_b1_tuned`, `P3_with_tilt_gated_b1_tuned`) and writes `reproduced_summary_table.csv` and `reproduction_report.json` to `reproduced_outputs/` (git-ignored).

### 3.3 Custom Model Subset

```bash
python -B scripts/reproduce_ch28_evaluation.py --models C3_gated_b1_tuned,C2_gated_b1_tuned,Wheel
```

## 4. Auditing Published Artifacts Directly

| Artifact | Path | Description |
| :--- | :--- | :--- |
| Main 17-Model Table | `results/mst_main_summary_table.csv` | Complete `H`, `S0`, `P0`, `S1–S6`, `P1–P5`, `300 rpm P1–P5`, `NT_all11`, `all13`, and 6-leg real two-stage metrics |
| Paired Bootstrap CIs | `results/bootstrap_paired_ci.csv` | 18-cluster × 5,000 paired bootstrap CIs for `C3_gated_b1_tuned` vs. all comparators |
| WS4 Static Scale Sensitivity | `results/scale_sensitivity_ws4.csv` | Frozen B1 (`50.1355 mm/rev`) vs. independent static WS4 (`50.04839 mm/rev`) |
| Red-Team Stress Audit | `results/redteam_breach_audit.json` | Full 26,136-run breakdown across 5 suites (wireless, compound, blackout, shifts) |
| Real Two-Stage Breakdown | `results/special6_two_stage_summary.csv` | Per-leg breakdown of `HD±`, `HX±`, `HA±` + `C27S02_A1` sensitivity |
| Custody & Seal Audit | `results/custody_audit.json`, `results/seal_and_spotcheck.json` | Boot IDs, PLC V2 `0/40,081` mismatch proof, SHA-256 verification & spot checks |
| ARM64 & Live Sidecar | `data/pi4b_realtime/` | `5–200 Hz` Pi 4B pure-NumPy benchmark & 336 real concurrent hardware receipts |
