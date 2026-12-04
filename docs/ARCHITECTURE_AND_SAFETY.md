# Architecture, Causal Signal Model, and Fail-Passive Safety Interlock

## 1. Measurement System & Asynchronous Telemetry Model

The single-axis 1 m linear rail testbed integrates three independent measurement subsystems:
1. **Wheel Encoder (`ES3` Servo Drive over Modbus RTU)**: High-resolution incremental encoder counts sampled via polling transactions (`t_tx`, `t_rx` host monotonic timestamps).
2. **Tri-IMU Array (`ESP32` over 2.4 GHz Wi-Fi UDP/TCP)**: Three rigidly mounted 6-axis IMUs (`ch0`, `ch1`, `ch2`) transmitting time-stamped linear accelerations and angular rates, calibrated offline for rail-axis projection, gain, and inter-channel lag (`weights/calibration/tri_imu_calibration_F0.json`).
3. **Reference Laser Distance Sensor (`Siemens S7-1200 G2` PLC V2)**: Used **exclusively** for offline ground-truth metrology and pre-motion static calibration—never fed into any estimator at runtime.

### PLC V2 3-Phase Atomic Ring-Buffer Protocol (`src/wheel_slip_imu/hardware/ch27_capture_v2.py`)

To prevent torn reads between asynchronous PLC scan cycles and external HTTP/Web-API polling, the S7-1200 G2 `LaserTelemetryV2` DB maintains a 64-slot ring buffer guarded by a 3-phase sequence protocol (`seq_start`, payload `{laser_mm, scan_counter, plc_utc_ns}`, `seq_end`). Any record where `seq_start != seq_end` or `seq` wraps during read is rejected at capture time. Across the post-calibration campaign, this protocol achieved **`0 / 40,081`** same-scan mismatches.

---

## 2. Causal Transaction-Clock Alignment (`aligned_physics.py`, `observer_innov.py`)

Standard uniform resampling introduces non-causal lookahead or skew under Modbus polling jitter and wireless Wi-Fi bursts. Instead, every estimator operates strictly on the **causal transaction-clock grid**:
- Each tick `k` is anchored to a completed wheel-encoder transaction with strictly causal ingress watermark `t_cutoff[k]`.
- Tri-IMU streams are projected onto the calibrated rail axis and summarized over each transaction interval via causal zero-order-hold (ZOH) moments (`acc_mean`, `acc_std`, inter-IMU disagreement, and packet freshness/age) using only packets received before `t_cutoff[k]`.
- Lagged kinematic innovations (`observer_innov.py`) compare wheel-derived velocity/acceleration differences against ZOH inertial increments to isolate wheel slip (`S0`, `S1–S6`) and wheel pause/lock (`P0`, `P1–P5`) from legitimate acceleration/deceleration transients (e.g., two-stage speed transitions `HD±`, `HX±`, `HA±`).

---

## 3. Frozen `C3` Estimator (`models_frozen.py`, `weights/C3/`)

`C3` is a 5-seed ensemble (`seeds = 7, 11, 23, 31, 42`) of compact causal neural residual estimators exported directly to JSON weight matrices (`115.7 KB` consolidated in `weights/sidecar/c3_frozen_bundle.json`) and evaluated purely in NumPy (`float64`):
- **Output parameterization**: Predicts bounded incremental slip compensation `Δc[k]` added to raw wheel displacement `w[k]`, ensuring zero drift when the carriage is stationary or nominal (`H` healthy false compensation `park MAE = 0.010 mm`, `full max = 0.265 mm`).
- **Training provenance**: Trained exclusively on the 17 pre-calibration `B1` legs with multi-fault augmentation (`S0/P0` + `S1–S6` + `P1–P5`) and completely frozen prior to rail realignment and Ch.27 data collection.

---

## 4. `WS6-fail-passive-1` Outer Safety Interlock (`fail_passive_interlock.py`)

Data-driven inertial compensators can emit large false corrections when upstream communication contracts degrade (e.g., clock shifts, wireless bursts, or multi-IMU blackouts). `FailPassiveInterlockWrapper` enforces **13 deterministic runtime triggers** grouped into four classes:

1. **Ingress & Completeness Guards**: `INGRESS_WATERMARK_UNAVAILABLE`, missing or non-monotonic transaction timestamps, and insufficient active IMU channel count (`active_imu_channels < 2`).
2. **Clock-Alignment Envelope (`|Δt| ≤ 15 ms`)**: Detects host/IMU timestamp drift or out-of-envelope clock shifts; outside `±15 ms`, the wrapper latches `100%` of samples (`0 / 720` breaches on `shift_outside_15ms`).
3. **Wireless Delay & Backlog Guards**: Monitors IMU packet age, burst backlog arrival, and post-blackout recovery windows to prevent stale acceleration impulses from being integrated after a dropout (`0 / 360` wireless breaches, `0 / 1,728` blackout breaches, `0 / 648` compound breaches).
4. **Hysteresis & Fail-Passive Fallback**: When any guard triggers, compensation emission is gated (`Δc_emitted = 0`) and the published estimate falls back monotonically to wheel odometry (`y[k] = w[k]`) until clean re-arm conditions are satisfied.

### Production vs. Experimental Deployment Architecture

- **Intended Production Deployment**: Industrial PC (IPC) receiving encoder and IMU frames over in-memory shared queues / industrial fieldbus, executing the pure-NumPy (or C/C++ port) `C3 + Interlock` step inline in `< 1 ms` on x86_64.
- **Experimental Hardware Sidecar (`pi_c3_sidecar.py`)**: Verified on a Raspberry Pi 4B (`aarch64`, 1.8 GHz) using cross-process JSONL log tailing and per-tick `os.fsync()` receipts strictly to establish bit-exact (`0.000e+00 mm`) real-time audit provenance without touching the safety-critical acquisition process.
