#!/usr/bin/env python3
"""Ch27 self-contained native Pi servo alignment, causal per-IMU bias QC, and V2 laser audit.

Produces 100% WS4 raw_adapter.py-compatible trial artifacts:
  - servo_pi_time.csv
  - bias_applied.json
  - bias_next.json
  - prefix_check.json
  - imu_debiased.csv.gz
  - continuous_qc.json

Enforces Ch27 preregistration thresholds:
  - raw_prefix_min_s >= 8.0 s
  - raw_tail_min_s >= 7.25 s
  - PLC V2 atomic snapshot & 0/N DistanceMm vs RawCounts/10 mismatch check
  - Prefix/tail > 1.0 mm clear-flag laser outlier check
  - Optional two-stage platform exposure QC for special 6-leg track
"""
from __future__ import annotations

import csv
import gzip
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import statistics
import struct
import tempfile
import time
from typing import Any

from ch27_es3_protocol import COUNTS_PER_UNIT, MM_PER_COUNT, save_json
from ch27_two_stage_motion import check_two_stage_platform

NS = 10**9
_KIND_LENGTHS = {1: 11, 2: 13, 3: 19}

CH27_QC_CRITERIA: dict[str, Any] = {
    "schema_version": "ch27_qc_criteria_v1",
    "min_prefix_s": 8.0,
    "min_tail_s": 7.25,
    "encoder_rest_band_counts": 100,
    "encoder_min_window_samples": 5,
    "encoder_max_gap_s": 0.35,
    "imu_min_static_frames_per_channel": 100,
    "imu_min_static_span_s": 1.5,
    "imu_trim_fraction": 0.1,
    "prefix_window_margin_start_s": 0.2,
    "prefix_window_duration_s": 2.2,
    "prefix_window_margin_before_onset_s": 0.15,
    "tail_window_settle_after_stop_s": 1.0,
    "tail_window_duration_s": 5.0,
    "tail_window_margin_before_end_s": 0.2,
    "laser_nominal_hz": 10.0,
    "laser_min_common_coverage_ratio": 0.50,
    "laser_max_common_gap_s": 2.0,
    "laser_strict_gap_ms": 200.0,
    "laser_min_window_reads": 2,
    "laser_max_window_gap_s": 1.5,
    "laser_static_max_abs_dev_mm": 1.0,  # Ch27 preregistration laser_clear_outlier_mm = 1.0
    "laser_min_displacement_mm": 0.5,
    "encoder_min_displacement_mm": 1.0,
    "laser_encoder_abs_tol_mm": 2.0,
    "laser_encoder_rel_tol": 0.25,
    "min_static_raw_accel_norm_counts": 500.0,
    "max_mount_norm_rel_change": 0.10,
    "max_mount_gravity_angle_deg": 5.0,
    "pre_motion_encoder_still_counts": 100,
    "pre_motion_laser_still_mm": 1.5,
}


class QCError(ValueError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None, *, category: str = "qc_failure"):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}
        self.category = category


def align_native_servo(source: Path, target: Path) -> list[dict[str, str]]:
    """Native Pi monotonic alignment (self-contained equivalent of pi_grid074 align_servo.py)."""
    records = [json.loads(line) for line in Path(source).open("r", encoding="utf-8") if line.strip()]
    probes = [e["data"] for e in records if e.get("kind") == "clock"]
    native = [
        e["data"]
        for e in records
        if e.get("kind") == "clock_domain" and e.get("data", {}).get("domain") == "pi_monotonic_ns_native"
    ]
    if not native:
        raise QCError("MISSING_CLOCK_DOMAIN", "Ch27 requires native Pi clock_domain=pi_monotonic_ns_native")
    if probes:
        raise QCError("FABRICATED_CLOCK_PROBES", "Fabricated PC clock probes forbidden for native Pi backend")
    sessions = {d["pi_boot"] for d in native}
    if len(sessions) != 1:
        raise QCError("BOOT_CONTINUITY_LOST", "Expected a single Pi boot session in servo.jsonl")

    samples: dict[tuple[str, int], tuple[int, int, int | None, int]] = {}
    for e in records:
        kind = e.get("kind")
        if kind == "feedback":
            d = e["data"]
            v = d["value"]
            if v.get("pi_boot") not in sessions:
                raise QCError("BOOT_CONTINUITY_LOST", "Feedback pi_boot changed")
            for name in ("actual_rpm", "encoder_counts"):
                interval = v["feedback"][name + "_interval"]
                a, b = int(interval["pc_tx_begin_ns"]), int(interval["pc_rx_done_ns"])
                lower = int(d["pi_request_ns"]) if v.get("source") == "fresh" else None
                key = (name, a)
                if key not in samples:
                    samples[key] = (b, int(v["feedback"][name]), lower, int(d["pi_receive_ns"]))
        elif kind == "transaction" and isinstance(e.get("data"), dict) and e["data"].get("event") == "receive":
            w = e["data"]
            rx = bytes.fromhex(w["rx"])
            if not w.get("crc_valid") or rx[:2] != b"\x01\x03":
                continue
            if rx[2:5] == bytes.fromhex("121104") and len(rx) == 11:
                name, data = "encoder_counts", rx[7:9] + rx[5:7]
            elif rx[2:5] == bytes.fromhex("120102") and len(rx) == 9:
                name, data = "actual_rpm", rx[5:7]
            else:
                continue
            a, b = int(w["pc_tx_begin_ns"]), int(w["pc_rx_done_ns"])
            value = int.from_bytes(data, "big", signed=True)
            key = (name, a)
            if key in samples and samples[key][:2] != (b, value):
                raise QCError("WIRE_VALUE_MISMATCH", "Wire and published servo value mismatch")
            samples.setdefault(key, (b, value, None, int(e["pi_log_ns"])))

    rows_out: list[dict[str, str]] = []
    header = [
        "field",
        "value",
        "pc_tx_ns",
        "pc_rx_ns",
        "pi_order_lower_ns",
        "pi_order_upper_ns",
        "pi_mapped_lower_ns",
        "pi_mapped_upper_ns",
        "pi_mid_ns",
        "pi_first_available_ns",
        "mapping",
    ]
    with Path(target).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        for (name, a), (b, value, lo, hi) in sorted(samples.items(), key=lambda kv: kv[0][1]):
            valid = a <= b and a <= hi and (lo is None or lo <= b)
            row = [
                name,
                str(value),
                str(a),
                str(b),
                str(a),
                str(b),
                str(a) if valid else "",
                str(b) if valid else "",
                str((a + b) // 2) if valid else "",
                str(hi),
                "bracketed" if valid else "inconsistent",
            ]
            writer.writerow(row)
            if valid and name == "encoder_counts":
                rows_out.append(dict(zip(header, row)))
    return rows_out


def _accel_norm(vec3: list[float] | tuple[float, ...]) -> float:
    return math.sqrt(vec3[0] ** 2 + vec3[1] ** 2 + vec3[2] ** 2)


def _vector_angle_deg(v1: list[float], v2: list[float]) -> float:
    n1, n2 = _accel_norm(v1), _accel_norm(v2)
    if n1 <= 0.0 or n2 <= 0.0:
        return 180.0
    dot = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _extract_encoder_from_feedback(item: Any) -> int | None:
    if not isinstance(item, dict):
        return None
    val = item.get("value", item)
    if isinstance(val, dict) and isinstance(val.get("feedback"), dict):
        val = val["feedback"]
    if not isinstance(val, dict):
        return None
    for key in ("encoder_counts", "encoder", "position_counts", "position"):
        v = val.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return int(round(v))
    return None


def classify_attempt_motion(folder: Path, *, criteria: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify whether a failed/completed trial had physical motion, none, or ambiguous outcome."""
    cfg = dict(CH27_QC_CRITERIA)
    if criteria:
        cfg.update(criteria)
    folder = Path(folder)
    attempt_path = folder / "attempt.json"
    if not attempt_path.exists():
        return {
            "physical_motion_status": "ambiguous",
            "failure_code": "MISSING_ATTEMPT_METADATA",
            "counts_as_physical_leg": False,
            "reason": "attempt.json missing; physical motion cannot be ruled out",
        }
    meta = json.loads(attempt_path.read_bytes())
    servo_path = folder / "servo.jsonl"
    transactions: list[dict[str, Any]] = []
    feedback_encoders: list[int] = []
    move_requests = 0
    if servo_path.exists():
        for line in servo_path.open("r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            data = rec.get("data")
            if kind == "transaction" and isinstance(data, dict):
                transactions.append(data)
            elif kind == "feedback":
                enc = _extract_encoder_from_feedback(data)
                if enc is not None:
                    feedback_encoders.append(enc)
            elif kind == "move_request":
                move_requests += 1

    encoder_span = (max(feedback_encoders) - min(feedback_encoders)) if len(feedback_encoders) >= 2 else None
    laser_span = None
    raw_str = meta.get("joint_archive")
    if raw_str:
        laser_path = Path(raw_str) / "laser.jsonl"
        if laser_path.exists():
            clean_d = []
            for line in laser_path.open("r", encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("field_errors") and row.get("quality_flags_clear") and row.get("distance_mm") is not None:
                    d = float(row["distance_mm"])
                    if math.isfinite(d):
                        clean_d.append(d)
            if len(clean_d) >= 2:
                laser_span = max(clean_d) - min(clean_d)

    term = meta.get("servo_terminal") if isinstance(meta.get("servo_terminal"), dict) else {}
    term_state = term.get("state")
    motion_submitted = bool(meta.get("motion_submitted")) or move_requests > 0
    tx_events = [t.get("event") for t in transactions]
    has_write_tx = any(
        t.get("event") == "send" and str(t.get("tx", "")).replace(" ", "").lower().startswith(("0106", "0110"))
        for t in transactions
    )
    moved_by_tx = any(ev in ("leg_start", "leg_complete", "released", "released_rest") for ev in tx_events)
    moved_by_state = term_state == "complete" or bool(meta.get("acquired"))
    moved_by_enc = encoder_span is not None and encoder_span > cfg["pre_motion_encoder_still_counts"]
    moved_by_laser = laser_span is not None and laser_span > cfg["pre_motion_laser_still_mm"]

    if moved_by_tx or moved_by_state or moved_by_enc or moved_by_laser:
        return {
            "physical_motion_status": "confirmed_moved",
            "failure_code": None if meta.get("acquired") else "POST_MOTION_ACQUISITION_FAILURE",
            "counts_as_physical_leg": True,
            "reason": "Physical motion evidenced by servo transactions, completion, or sensor displacement",
        }
    if (
        (not motion_submitted)
        or (term_state == "failed" and len(transactions) == 0)
        or (
            term_state == "failed"
            and not has_write_tx
            and encoder_span is not None
            and encoder_span <= cfg["pre_motion_encoder_still_counts"]
        )
    ):
        return {
            "physical_motion_status": "confirmed_none",
            "failure_code": "PRE_MOTION_ACQUISITION_ERROR",
            "counts_as_physical_leg": False,
            "reason": "No motion occurred; sensors remained within stationary bounds",
        }
    return {
        "physical_motion_status": "ambiguous",
        "failure_code": "AMBIGUOUS_MOTION_OUTCOME",
        "counts_as_physical_leg": False,
        "reason": "Motion submitted without conclusive pre-motion failure",
    }


def _estimate_bias(
    bank: dict[str, list[tuple[int, int, int, int, tuple[int, ...], str]]],
    win: tuple[int, int],
    reason: str,
    slot: str,
    esp_boot: str,
    pi_boot: str,
    *,
    max_receive_ns: int | None = None,
    allowed_ops: tuple[str, ...] | None = None,
    min_frames: int = 100,
    min_span_s: float = 1.5,
    trim_frac: float = 0.1,
    min_accel_norm: float = 500.0,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    overall_avail = 0
    min_span_ns = int(round(min_span_s * NS))
    for ch in ("1", "2", "3"):
        rows = []
        for low, high, rx, seq, values, op in bank.get(ch, []):
            if low < win[0] or high > win[1]:
                continue
            if max_receive_ns is not None and rx > max_receive_ns:
                continue
            if allowed_ops is not None and op not in allowed_ops:
                continue
            rows.append((low, high, rx, seq, values, op))
        if len(rows) < min_frames or (rows[-1][0] - rows[0][1]) < min_span_ns:
            code = "LATE_PACKET_ONLINE_CAUSALITY_VIOLATION" if (max_receive_ns is not None or allowed_ops is not None) else "INSUFFICIENT_STATIC_IMU_FRAMES"
            raise QCError(code, f"Channel {ch} static IMU frames insufficient ({len(rows)})")
        offsets = []
        for axis in range(6):
            vals = sorted(r[4][axis] for r in rows)
            trim = int(len(vals) * trim_frac)
            if len(vals) - 2 * trim <= 0:
                trim = 0
            offsets.append(statistics.fmean(vals[trim : len(vals) - trim]))
        norm = _accel_norm(offsets[:3])
        if norm < min_accel_norm:
            raise QCError("DOUBLE_GRAVITY_SUBTRACTION_GUARD", f"Channel {ch} raw static accel norm {norm:.2f} < {min_accel_norm}")
        ch_avail = max(r[2] for r in rows)
        overall_avail = max(overall_avail, ch_avail)
        op_counts = {"T": 0, "G": 0, "unknown": 0}
        for r in rows:
            op_counts[r[5] if r[5] in op_counts else "unknown"] += 1
        out[ch] = {
            "offset_counts": offsets,
            "accel_norm_counts": norm,
            "n": len(rows),
            "first_seq": rows[0][3],
            "last_seq": rows[-1][3],
            "available_pi_ns": ch_avail,
            "transport_counts": op_counts,
            "temperature_raw_median": statistics.median(r[4][6] for r in rows),
        }
    return {
        "schema_version": "continuous_bias_v1",
        "source": slot,
        "boot": esp_boot,
        "pi_boot": pi_boot,
        "basis": reason,
        "frame_domain": "sensor_native_raw_counts",
        "gravity_projection_included_in_accel_offset": True,
        "window_pi_ns": [int(win[0]), int(win[1])],
        "available_pi_ns": int(overall_avail),
        "axes": ["ax", "ay", "az", "gx", "gy", "gz"],
        "units": "sensor raw counts",
        "channels": out,
    }


def _load_imu_bank(imu_dir: Path) -> tuple[dict[str, list[tuple[int, int, int, int, tuple[int, ...], str]]], dict[str, int], dict[str, int]]:
    bank: dict[str, list[tuple[int, int, int, int, tuple[int, ...], str]]] = {"1": [], "2": [], "3": []}
    stream_counts: dict[str, int] = {}
    transport_kind3 = {"T": 0, "G": 0, "unknown": 0}
    with (imu_dir / "imu_original.jsonl").open("r", encoding="utf-8") as frames, (
        imu_dir / "imu_time_mapping.jsonl"
    ).open("r", encoding="utf-8") as times:
        for a, b in zip_longest(frames, times):
            if a is None or b is None:
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "IMU raw and time-mapping line count mismatch")
            row = json.loads(a)
            if not isinstance(row, list) or len(row) != 7:
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "Malformed IMU raw record")
            seq, _sseq, us, _cfg_id, ch, kind, hexstr = row
            if ch not in (1, 2, 3) or kind not in (1, 2, 3):
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "Invalid IMU channel or kind")
            t = json.loads(b)
            if not t.get("valid") or (seq, ch, us, kind) != (t.get("seq"), t.get("channel"), t.get("esp_read_us"), t.get("wire_id")):
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "IMU time-mapping provenance mismatch")
            rx_ns = int(t["pc_receive_ns"])
            low_ns = int(t["pc_lower_ns"])
            high_ns = int(t["pc_upper_ns"])
            if rx_ns < low_ns or high_ns < low_ns:
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "IMU monotonic/receive timestamp violation")
            data = bytes.fromhex(hexstr)
            expected_len = _KIND_LENGTHS[kind]
            if len(data) != expected_len or data[0] != 0x55 or data[1] != 0x55 or data[2] != kind or data[3] + 5 != expected_len:
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "Invalid IMU frame layout")
            if (sum(data[:-1]) & 255) != data[-1]:
                raise QCError("IMU_DATA_INTEGRITY_ERROR", "Invalid IMU frame checksum")
            sk_key = f"ch{ch}_kind{kind}"
            stream_counts[sk_key] = stream_counts.get(sk_key, 0) + 1
            if kind == 3:
                op = t.get("transport_operation")
                if op not in ("T", "G"):
                    op = "unknown"
                transport_kind3[op] += 1
                bank[str(ch)].append((low_ns, high_ns, rx_ns, seq, struct.unpack("<7h", data[4:-1]), op))
    if len(stream_counts) != 9:
        raise QCError("INCOMPLETE_IMU_ARCHIVE", f"Expected 9 raw IMU streams, found {len(stream_counts)}")
    return bank, stream_counts, transport_kind3


def extract_stationary_setup_bias(joint_archive: Path, slot_name: str, pi_boot: str) -> dict[str, Any]:
    """Extract a verified stationary causal bias from a skipped-setup stationary joint capture."""
    summary = json.loads((Path(joint_archive) / "summary.json").read_bytes())
    if not summary.get("passed"):
        raise QCError("INCOMPLETE_IMU_ARCHIVE", "Stationary setup joint summary passed=False")
    bounds = summary["overlap"]
    imu_dir = Path(joint_archive) / "imu" / bounds["imu_directory"]
    bank, _, _ = _load_imu_bank(imu_dir)
    lo = int(bounds["clock_bound_common_start_ns"])
    hi = int(bounds["clock_bound_common_end_ns"])
    win_a = lo + int(0.5 * NS)
    win_b = min(hi - int(0.2 * NS), win_a + int(5.0 * NS))
    return _estimate_bias(
        bank,
        (win_a, win_b),
        "stationary_setup_already_at_start",
        slot_name,
        bounds["imu_boot_id"],
        pi_boot,
        allowed_ops=("T",),
    )


def evaluate_ch27_trial(
    folder: Path,
    *,
    prior: dict[str, Any] | None = None,
    expected_laser_sign: int = -1,
    require_plc_v2: bool = True,
    plan_override: dict[str, Any] | None = None,
    require_online_bootstrap: bool = False,
    write_artifacts: bool = True,
    criteria: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate one Ch27 acquired leg and emit continuous_qc.json + WS4-compatible bias artifacts."""
    cfg = dict(CH27_QC_CRITERIA)
    if criteria:
        cfg.update(criteria)
    folder = Path(folder)
    attempt_path = folder / "attempt.json"
    if not attempt_path.exists():
        raise QCError("ACQUISITION_FAILED", f"Missing attempt.json in {folder}", category="acquisition_failure")
    meta = json.loads(attempt_path.read_bytes())
    if not meta.get("acquired"):
        raise QCError(
            "ACQUISITION_FAILED",
            "Source capture failed: " + str(meta.get("servo_terminal", meta.get("error", ""))),
            category="acquisition_failure",
        )
    plan = dict(meta.get("plan") or {})
    if plan_override:
        plan.update(plan_override)
    cmd_dir = int(plan["command_direction"])
    if cmd_dir not in (-1, 1):
        raise QCError("ACQUISITION_FAILED", f"Invalid command_direction={cmd_dir}", category="acquisition_failure")

    min_prefix_s = max(float(cfg["min_prefix_s"]), float(plan.get("minimum_raw_prefix_s", cfg["min_prefix_s"])))
    min_tail_s = max(float(cfg["min_tail_s"]), float(plan.get("minimum_stop_tail_s", cfg["min_tail_s"])))
    if plan.get("is_setup"):
        # Setup moves are engineering-only; allow shorter prefix if configured
        min_prefix_s = float(plan.get("minimum_raw_prefix_s", 2.6))

    raw = Path(meta["joint_archive"])
    summary = json.loads((raw / "summary.json").read_bytes())
    if not summary.get("passed"):
        raise QCError("INCOMPLETE_IMU_ARCHIVE", "Joint archive summary passed=False", category="acquisition_failure")
    bounds = summary["overlap"]
    imu_dir = raw / "imu" / bounds["imu_directory"]
    imu_meta = json.loads((imu_dir / "summary.json").read_bytes())
    if not (
        imu_meta.get("quality_passed")
        and imu_meta.get("board_released")
        and imu_meta.get("integrity", {}).get("source_sequences_continuous")
    ):
        raise QCError("INCOMPLETE_IMU_ARCHIVE", "Incomplete IMU archive", category="acquisition_failure")

    # Align native Pi servo timestamps
    if write_artifacts:
        positions = align_native_servo(folder / "servo.jsonl", folder / "servo_pi_time.csv")
    else:
        with tempfile.TemporaryDirectory() as td:
            positions = align_native_servo(folder / "servo.jsonl", Path(td) / "servo_pi_time.csv")
    if not positions:
        raise QCError("UNSUPPORTED_REST_EVIDENCE", "No bracketed encoder observations")

    with (folder / "servo.jsonl").open("r", encoding="utf-8") as sfh:
        records = [json.loads(line) for line in sfh if line.strip()]
    transactions = [r["data"] for r in records if r.get("kind") == "transaction" and isinstance(r.get("data"), dict)]
    events = {t["event"]: t for t in transactions if "event" in t}
    for req_ev in ("leg_start", "released", "released_rest"):
        if req_ev not in events:
            raise QCError("MISSING_SERVO_TRANSACTION_EVENT", f"Missing transaction event {req_ev!r}")

    onset = int(events["leg_start"]["pc_ns"])
    release_ns = int(events["released"]["verified_ns"])
    tail_ev = events["released_rest"]
    tail_start_ns = int(tail_ev["start_ns"])
    tail_end_ns = int(tail_ev["end_ns"])

    # Read and audit laser.jsonl (PLC V2 verification + reference checks)
    laser_path = raw / "laser.jsonl"
    if not laser_path.exists():
        raise QCError("LASER_COVERAGE_FAILURE", f"Missing laser.jsonl in {raw}", category="reference_only_failure")
    all_laser_rows = [json.loads(line) for line in laser_path.open("r", encoding="utf-8") if line.strip()]
    v2_rows = [r for r in all_laser_rows if r.get("schema") == 2]
    v2_mismatches = sum(1 for r in all_laser_rows if r.get("consistency_ok") is False)
    v2_comparable = sum(1 for r in all_laser_rows if r.get("consistency_ok") is not None)
    v2_atomic_ok = (
        len(all_laser_rows) > 0
        and len(v2_rows) == len(all_laser_rows)
        and all(r.get("guard_passed") for r in v2_rows)
        and v2_mismatches == 0
    )
    if require_plc_v2 and not v2_atomic_ok:
        raise QCError(
            "PLC_V2_ATOMIC_VERIFICATION_FAILED",
            f"PLC V2 required: schema2={len(v2_rows)}/{len(all_laser_rows)}, mismatches={v2_mismatches}/{v2_comparable}",
            category="reference_only_failure",
        )

    clean_laser = [
        r
        for r in all_laser_rows
        if not r.get("field_errors")
        and r.get("quality_flags_clear")
        and r.get("distance_mm") is not None
        and math.isfinite(float(r["distance_mm"]))
    ]
    if not clean_laser:
        raise QCError("LASER_COVERAGE_FAILURE", "No clean laser observation", category="reference_only_failure")
    clean_laser.sort(key=lambda r: int(r["pi_request_ns"]))

    lo = max(int(bounds["clock_bound_common_start_ns"]), int(clean_laser[0]["pi_response_ns"]))
    hi = min(int(bounds["clock_bound_common_end_ns"]), int(clean_laser[-1]["pi_request_ns"]))
    stop = max(tail_start_ns, release_ns)
    end = min(tail_end_ns, hi)
    start = max(lo, int(positions[0]["pi_mapped_upper_ns"]))

    if (onset - start) < min_prefix_s * NS or (end - stop) < min_tail_s * NS:
        raise QCError(
            "INSUFFICIENT_PREFIX_OR_TAIL",
            f"Prefix {(onset - start) / NS:.3f}s (need >={min_prefix_s}s) or tail {(end - stop) / NS:.3f}s (need >={min_tail_s}s)",
            {"prefix_s": (onset - start) / NS, "tail_s": (end - stop) / NS},
        )

    def position_window(a: int, b: int, label: str) -> tuple[float, dict[str, Any]]:
        selected = [
            r for r in positions if int(r["pi_mapped_lower_ns"]) >= a and int(r["pi_mapped_upper_ns"]) <= b
        ]
        if len(selected) < int(cfg["encoder_min_window_samples"]):
            raise QCError("UNSUPPORTED_REST_EVIDENCE", f"Missing stationary encoder support in {label}")
        ts = [int(r["pi_mid_ns"]) for r in selected]
        max_gap_ns = max(y - x for x, y in zip([a] + ts, ts + [b]))
        if max_gap_ns > cfg["encoder_max_gap_s"] * NS:
            raise QCError("UNSUPPORTED_REST_EVIDENCE", f"Encoder gap {max_gap_ns / NS:.3f}s in {label}")
        xs = [int(r["value"]) for r in selected]
        center = statistics.median(xs)
        max_dev = max(abs(x - center) for x in xs)
        if max_dev > int(cfg["encoder_rest_band_counts"]):
            raise QCError("UNSUPPORTED_REST_EVIDENCE", f"Motion in stationary window {label}: max_dev={max_dev}")
        return center, {
            "window_pi_ns": [int(a), int(b)],
            "center_counts": center,
            "max_abs_dev_counts": max_dev,
            "sample_count": len(selected),
            "max_gap_s": round(max_gap_ns / NS, 6),
        }

    prefix_a = start + int(cfg["prefix_window_margin_start_s"] * NS)
    prefix_b = min(
        prefix_a + int(cfg["prefix_window_duration_s"] * NS),
        onset - int(cfg["prefix_window_margin_before_onset_s"] * NS),
    )
    tail_a = stop + int(cfg["tail_window_settle_after_stop_s"] * NS)
    tail_b = min(
        tail_a + int(cfg["tail_window_duration_s"] * NS),
        end - int(cfg["tail_window_margin_before_end_s"] * NS),
    )

    x0, prefix_enc_ev = position_window(prefix_a, prefix_b, "prefix")
    x1, tail_enc_ev = position_window(tail_a, tail_b, "tail_bias")

    # Laser coverage & static outlier (>1 mm) verification
    common_laser = [r for r in clean_laser if int(r["pi_request_ns"]) >= start and int(r["pi_response_ns"]) <= end]
    common_span_s = (end - start) / NS
    cov_ratio = len(common_laser) / (common_span_s * float(cfg["laser_nominal_hz"])) if common_span_s > 0 else 0.0
    if len(common_laser) < 2 or cov_ratio < float(cfg["laser_min_common_coverage_ratio"]):
        raise QCError("LASER_COVERAGE_FAILURE", f"Low laser coverage {cov_ratio:.2%}", category="reference_only_failure")
    common_mids = [(int(r["pi_request_ns"]) + int(r["pi_response_ns"])) // 2 for r in common_laser]
    laser_max_gap_ns = max(y - x for x, y in zip([start] + common_mids, common_mids + [end]))
    if laser_max_gap_ns > float(cfg["laser_max_common_gap_s"]) * NS:
        raise QCError(
            "LASER_COVERAGE_FAILURE",
            f"Laser gap {laser_max_gap_ns / NS:.3f}s exceeds limit",
            category="reference_only_failure",
        )

    def laser_window(win: tuple[int, int], label: str) -> tuple[float, dict[str, Any]]:
        rows_w = [r for r in common_laser if int(r["pi_request_ns"]) >= win[0] and int(r["pi_response_ns"]) <= win[1]]
        if len(rows_w) < int(cfg["laser_min_window_reads"]):
            raise QCError("LASER_COVERAGE_FAILURE", f"Missing laser reads in {label}", category="reference_only_failure")
        ds = [float(r["distance_mm"]) for r in rows_w]
        med = statistics.median(ds)
        max_dev = max(abs(d - med) for d in ds)
        outliers_gt_1mm = sum(1 for d in ds if abs(d - med) > 1.0)
        if max_dev > float(cfg["laser_static_max_abs_dev_mm"]):
            raise QCError(
                "LASER_STATIC_OUTLIER",
                f"Static laser outlier in {label}: max_dev={max_dev:.4f} mm > {cfg['laser_static_max_abs_dev_mm']} mm",
                category="reference_only_failure",
            )
        return med, {
            "reads": len(rows_w),
            "median_mm": round(med, 6),
            "max_abs_dev_mm": round(max_dev, 6),
            "outliers_gt_1mm": outliers_gt_1mm,
        }

    # Check full stationary prefix and tail for >1 mm clear-flag outliers per Ch27 protocol
    laser_prefix_med, laser_prefix_ev = laser_window((start, onset - int(0.15 * NS)), "full_prefix")
    laser_tail_med, laser_tail_ev = laser_window((stop + int(0.5 * NS), end), "full_tail")
    dlaser = laser_tail_med - laser_prefix_med
    encoder_counts = x1 - x0
    encoder_mm = encoder_counts * MM_PER_COUNT

    if encoder_counts * cmd_dir <= 0:
        raise QCError("DISPLACEMENT_OR_SIGN_MISMATCH", f"Encoder displacement {encoder_counts} contradicts direction {cmd_dir}")
    observed_laser_sign = 1 if (dlaser * encoder_mm) > 0 else -1
    if observed_laser_sign != expected_laser_sign:
        raise QCError(
            "DISPLACEMENT_OR_SIGN_MISMATCH",
            f"Laser sign {observed_laser_sign} != expected {expected_laser_sign}",
            category="reference_only_failure",
        )
    allowed_diff = max(float(cfg["laser_encoder_abs_tol_mm"]), float(cfg["laser_encoder_rel_tol"]) * abs(encoder_mm))
    signed_expected_laser_mm = expected_laser_sign * encoder_mm
    if abs(dlaser - signed_expected_laser_mm) > allowed_diff:
        raise QCError(
            "DISPLACEMENT_OR_SIGN_MISMATCH",
            f"Laser/encoder mismatch: dlaser={dlaser:.3f} vs expected={signed_expected_laser_mm:.3f}",
            category="reference_only_failure",
        )

    # Load IMU streams & estimate causal baselines
    bank, stream_counts, transport_kind3 = _load_imu_bank(imu_dir)
    esp_boot = bounds["imu_boot_id"]
    pi_boot = meta["pi_boot"]
    slot_name = meta["slot"]

    prim_all = _estimate_bias(bank, (prefix_a, prefix_b), "initial_stationary_prefix_all_frames", slot_name, esp_boot, pi_boot)
    after = _estimate_bias(bank, (tail_a, tail_b), "release_verified_and_encoder_stationary", slot_name, esp_boot, pi_boot)

    # Online live-T bootstrap: prefer completing before first release (start + 1.6 s) for WS4 raw_adapter compatibility
    first_release_ns = start + int(1.6 * NS)
    prim_online = None
    prim_online_err = None
    for (win_try, min_span_try, max_rx_try) in (
        ((start + int(0.02 * NS), first_release_ns - int(0.04 * NS)), 1.40, first_release_ns),
        ((prefix_a, prefix_b), 1.50, onset),
    ):
        try:
            prim_online = _estimate_bias(
                bank,
                win_try,
                "initial_stationary_prefix_online_live",
                slot_name,
                esp_boot,
                pi_boot,
                max_receive_ns=max_rx_try,
                allowed_ops=("T",),
                min_span_s=min_span_try,
            )
            break
        except QCError as exc:
            prim_online_err = str(exc)

    if prior is not None:
        if (prior.get("boot"), prior.get("pi_boot")) != (esp_boot, pi_boot):
            raise QCError("BOOT_CONTINUITY_LOST", "Prior bias boot mismatch")
        if int(prior["available_pi_ns"]) >= start:
            raise QCError("BIAS_CHRONOLOGY_OR_CAUSALITY_VIOLATION", "Prior bias available_pi_ns not strictly before leg start")
        for ch in ("1", "2", "3"):
            p_off = prior["channels"][ch]["offset_counts"]
            c_off = prim_all["channels"][ch]["offset_counts"]
            rel = abs(_accel_norm(c_off[:3]) - _accel_norm(p_off[:3])) / _accel_norm(p_off[:3])
            ang = _vector_angle_deg(p_off[:3], c_off[:3])
            if rel > cfg["max_mount_norm_rel_change"] or ang > cfg["max_mount_gravity_angle_deg"]:
                raise QCError("DOUBLE_GRAVITY_SUBTRACTION_GUARD", f"Ch{ch} gravity vector shifted (rel={rel:.4f}, ang={ang:.2f})")
        before = prior
        applied_mode = "prior_tail_causal"
        online_causal = True
        online_reason = None
    else:
        if prim_online is not None:
            before = prim_online
            applied_mode = "online_prefix_bootstrap"
            online_causal = True
            online_reason = None
        else:
            if require_online_bootstrap:
                raise QCError("LATE_PACKET_ONLINE_CAUSALITY_VIOLATION", f"Bootstrap lacks live T prefix: {prim_online_err}")
            before = prim_all
            applied_mode = "offline_prefix_bootstrap"
            online_causal = False
            online_reason = prim_online_err

    # Optional two-stage platform check for special healthy trajectories
    two_stage_qc = None
    if plan.get("is_special_two_stage"):
        fb_samples = []
        for t in transactions:
            if t.get("event") == "feedback" and "actual_rpm" in t and "encoder_counts" in t:
                ts = int(t.get("actual_rpm_interval", {}).get("pc_rx_done_ns", t["pi_ns"]))
                fb_samples.append((ts, int(t["actual_rpm"]), int(t["encoder_counts"])))
        fb_samples.sort(key=lambda r: r[0])
        two_stage_qc = check_two_stage_platform(
            fb_samples,
            waveform_id=str(plan["waveform_id"]),
            direction=cmd_dir,
            v1_rpm=float(plan["v1_rpm"]),
            v2_rpm=float(plan["v2_rpm"]),
            hold_stage=str(plan["hold_stage"]),
            hold_target_rpm=float(plan["hold_target_rpm"]),
            common_start_pi_ns=start,
            abs_tol_rpm=float(plan.get("platform_abs_tol_rpm", 5.0)),
            rel_tol=float(plan.get("platform_rel_tol", 0.10)),
            min_hold_s=float(plan.get("platform_min_hold_s", 0.4)),
            min_releases=int(plan.get("platform_min_releases", 2)),
        )
        if not two_stage_qc["passed"]:
            raise QCError(
                "INSUFFICIENT_TWO_STAGE_EXPOSURE",
                f"Special leg {plan['waveform_id']} failed platform QC: hold={two_stage_qc.get('hold_duration_s')}s, releases={two_stage_qc.get('releases_covered')}",
                details=two_stage_qc,
                category="insufficient_exposure",
            )

    if write_artifacts:
        gz_path = folder / "imu_debiased.csv.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["ch", "seq", "pi_lower_ns", "pi_upper_ns", "pi_available_ns", "ax", "ay", "az", "gx", "gy", "gz", "transport_op"])
            cutoff_ns = int(before["window_pi_ns"][1])
            for ch in ("1", "2", "3"):
                offsets = before["channels"][ch]["offset_counts"]
                for low, high, rx, seq, values, op in bank[ch]:
                    if low < cutoff_ns:
                        continue
                    w.writerow([ch, seq, low, high, rx, *[round(v - o, 5) for v, o in zip(values, offsets)], op])
        bias_applied_doc = dict(
            before,
            applied_to_slot=slot_name,
            applied_causality_mode=applied_mode,
            online_causal_supported=online_causal,
            debiased_output_file=str(gz_path),
        )
        save_json(folder / "bias_applied.json", bias_applied_doc)
        save_json(folder / "bias_next.json", after)
        save_json(folder / "prefix_check.json", prim_all)

    info = {
        "schema_version": "continuous_qc_result_v1",
        "ch27_qc_version": "ch27_qc_v1",
        "slot": slot_name,
        "raw": raw.name,
        "job": meta["job"],
        "cohort": plan.get("cohort"),
        "profile": plan.get("profile"),
        "command_direction": cmd_dir,
        "boot": esp_boot,
        "pi_boot": pi_boot,
        "servo_clock_domain": "pi_monotonic_ns_native",
        "prefix_s": round((onset - start) / NS, 6),
        "tail_s": round((end - stop) / NS, 6),
        "min_prefix_s": min_prefix_s,
        "min_tail_s": min_tail_s,
        "encoder_counts": encoder_counts,
        "encoder_mm": round(encoder_mm, 6),
        "laser_mm": round(dlaser, 6),
        "observed_laser_sign": observed_laser_sign,
        "expected_laser_sign": expected_laser_sign,
        "laser_prefix": laser_prefix_ev,
        "laser_tail": laser_tail_ev,
        "laser_coverage_ratio": round(cov_ratio, 6),
        "laser_common_max_gap_ms": round(laser_max_gap_ns / 1e6, 3),
        "v2_laser_audit": {
            "require_plc_v2": require_plc_v2,
            "atomic_plc_snapshot_verified": v2_atomic_ok,
            "total_rows": len(all_laser_rows),
            "v2_rows": len(v2_rows),
            "comparable_reads": v2_comparable,
            "mismatches": v2_mismatches,
        },
        "imu_frames": bounds["imu_frames"],
        "imu_stream_counts": stream_counts,
        "imu_kind3_transport_counts": transport_kind3,
        "leg_start_pi_ns": [onset, onset],
        "release_pi_ns": [release_ns, release_ns],
        "stop_upper_pi_ns": stop,
        "common_start_pi_ns": start,
        "common_end_pi_ns": end,
        "bias_source": before["source"],
        "bias_source_available_pi_ns": int(before["available_pi_ns"]),
        "bias_next_source": after["source"],
        "bias_next_available_pi_ns": int(after["available_pi_ns"]),
        "applied_causality_mode": applied_mode,
        "online_causal_supported": online_causal,
        "online_causal_reason": online_reason,
        "two_stage_platform_qc": two_stage_qc,
        "online_receipts_recorded": bool(meta.get("online_receipts_recorded", False)),
        "online_receipt_file": meta.get("online_receipt_file"),
        "rest_evidence": {"prefix": prefix_enc_ev, "tail": tail_enc_ev},
    }
    if write_artifacts:
        save_json(folder / "continuous_qc.json", info)
    return info, after
