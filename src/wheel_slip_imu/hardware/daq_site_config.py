#!/usr/bin/env python3
"""Site configuration loader, strict startup validator, and Ch27 design CSV builders.

Eliminates hardcoded installation constants (such as legacy HOME_LASER_MM = 1971.9)
by externalizing all geometric, serial, PLC V2, ESP 0.7.4, timing, and gauge metadata
into a validated JSON configuration file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SITE_CONFIG_SCHEMA = "ch27_site_config_v1"

MM_PER_TURN_DEFAULT = 49.791026702850466
COUNTS_PER_REV_DEFAULT = 131072
PTP_UNITS_PER_REV_DEFAULT = 10000
COUNTS_PER_UNIT_DEFAULT = COUNTS_PER_REV_DEFAULT / PTP_UNITS_PER_REV_DEFAULT
MM_PER_COUNT_DEFAULT = MM_PER_TURN_DEFAULT / COUNTS_PER_REV_DEFAULT

ALLOWED_FORMAL_RPMS = (20, 150, 300)
ALLOWED_FORMAL_DISTS = (50, 200, 600)
LEGACY_SLOT_RE = re.compile(r"^O(?:0[1-9]|[1-8][0-9]|90)(?:_|$)")

FORMAL_CSV_COLS = (
    "order",
    "slot",
    "cohort",
    "block",
    "cell_index",
    "round_trip_id",
    "pair",
    "leg",
    "speed_setting_rpm",
    "distance_setting_mm",
    "planned_encoder_direction",
    "encoder_start_offset_from_center_mm",
    "encoder_target_offset_from_center_mm",
    "laser_start_offset_from_center_mm",
    "laser_target_offset_from_center_mm",
    "acc_raw",
    "dec_raw",
    "capture_seconds",
    "minimum_raw_prefix_s",
    "minimum_stop_tail_s",
)

SPECIAL_CSV_COLS = (
    "order",
    "slot",
    "cohort",
    "waveform_id",
    "pair",
    "leg",
    "planned_encoder_direction",
    "v1_rpm",
    "v2_rpm",
    "hold_stage",
    "hold_target_rpm",
    "hold_target_s",
    "planned_hold_s",
    "total_distance_mm",
    "switch_distance_mm",
    "encoder_start_offset_from_center_mm",
    "encoder_target_offset_from_center_mm",
    "laser_start_offset_from_center_mm",
    "laser_target_offset_from_center_mm",
    "acc_raw",
    "dec_raw",
    "capture_seconds",
    "minimum_raw_prefix_s",
    "minimum_stop_tail_s",
    "platform_abs_tol_rpm",
    "platform_rel_tol",
    "platform_min_hold_s",
    "platform_min_releases",
)

# Pre-registered Ch27 special healthy two-stage waveforms (WS6 preregistration.json)
SPECIAL_WAVEFORM_SPECS = (
    {
        "waveform_id": "HD",
        "v1_rpm": 300,
        "v2_rpm": 100,
        "hold_stage": "stage2",
        "hold_target_rpm": 100,
        "hold_target_s": 0.6,
        "total_distance_mm": 520.0,
        "switch_distance_mm": 212.0,
        "acc_raw": 4000,
        "dec_raw": 6000,
        "capture_seconds": 35,
    },
    {
        "waveform_id": "HX",
        "v1_rpm": 300,
        "v2_rpm": 40,
        "hold_stage": "stage2",
        "hold_target_rpm": 40,
        "hold_target_s": 1.0,
        "total_distance_mm": 500.0,
        "switch_distance_mm": 225.0,
        "acc_raw": 4000,
        "dec_raw": 6000,
        "capture_seconds": 35,
    },
    {
        "waveform_id": "HA",
        "v1_rpm": 120,
        "v2_rpm": 300,
        "hold_stage": "stage1",
        "hold_target_rpm": 120,
        "hold_target_s": 0.6,
        "total_distance_mm": 540.0,
        "switch_distance_mm": 105.0,
        "acc_raw": 4000,
        "dec_raw": 6000,
        "capture_seconds": 35,
    },
)


class SiteConfigError(ValueError):
    """Raised when site configuration fails strict pre-run validation."""


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _req(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise SiteConfigError(f"Missing required config key '{section}.{key}'")
    return mapping[key]


def simulate_two_stage_kinematics(
    *,
    v1_rpm: float,
    v2_rpm: float,
    hold_stage: str,
    total_distance_mm: float,
    switch_distance_mm: float,
    acc_raw: int = 4000,
    dec_raw: int = 6000,
    mm_per_turn: float = MM_PER_TURN_DEFAULT,
) -> dict[str, float]:
    """Closed-form trapezoidal kinematics check for two-stage trajectories.

    ES3 bench empirical ramp rates (confirmed on O07 300rpm/600mm):
      a_acc (rpm/s) = 1_000_000 / acc_raw  (4000 -> 250.0 rpm/s)
      a_dec (rpm/s) = 1_000_000 / dec_raw  (6000 -> 166.67 rpm/s)
    """
    if v1_rpm <= 0 or v2_rpm <= 0:
        raise ValueError("v1_rpm and v2_rpm must be positive")
    if not (0.0 < switch_distance_mm < total_distance_mm):
        raise ValueError("switch_distance_mm must lie strictly inside (0, total_distance_mm)")
    if acc_raw <= 0 or dec_raw <= 0:
        raise ValueError("acc_raw and dec_raw must be positive")

    k_vel = mm_per_turn / 60.0  # (mm/s) per rpm
    a_acc = 1_000_000.0 / float(acc_raw)  # rpm/s
    a_dec = 1_000_000.0 / float(dec_raw)  # rpm/s

    # Stage 1: 0 -> v1, then hold/cruise at v1 until switch_distance_mm
    t_ramp1 = v1_rpm / a_acc
    d_ramp1 = 0.5 * (v1_rpm * k_vel) * t_ramp1
    if switch_distance_mm <= d_ramp1:
        raise ValueError(
            f"switch_distance_mm={switch_distance_mm} too short to reach v1={v1_rpm} rpm "
            f"(needs > {d_ramp1:.2f} mm)"
        )
    d_stage1_flat = switch_distance_mm - d_ramp1
    t_stage1_flat = d_stage1_flat / (v1_rpm * k_vel)

    # Transition: v1 -> v2
    if v2_rpm < v1_rpm:
        t_trans = (v1_rpm - v2_rpm) / a_dec
    else:
        t_trans = (v2_rpm - v1_rpm) / a_acc
    d_trans = 0.5 * ((v1_rpm + v2_rpm) * k_vel) * t_trans

    # Final braking: v2 -> 0
    t_brake = v2_rpm / a_dec
    d_brake = 0.5 * (v2_rpm * k_vel) * t_brake

    # Stage 2 flat cruise/hold
    d_stage2_flat = total_distance_mm - switch_distance_mm - d_trans - d_brake
    if d_stage2_flat <= 0.0:
        raise ValueError(
            f"total_distance_mm={total_distance_mm} insufficient for transition ({d_trans:.2f} mm) "
            f"+ final brake ({d_brake:.2f} mm) after switch ({switch_distance_mm:.2f} mm)"
        )
    t_stage2_flat = d_stage2_flat / (v2_rpm * k_vel)

    if hold_stage == "stage1":
        hold_duration_s = t_stage1_flat
        hold_distance_mm = d_stage1_flat
    elif hold_stage == "stage2":
        hold_duration_s = t_stage2_flat
        hold_distance_mm = d_stage2_flat
    else:
        raise ValueError(f"Unsupported hold_stage {hold_stage!r}")

    total_move_s = t_ramp1 + t_stage1_flat + t_trans + t_stage2_flat + t_brake
    min_releases_in_hold = int(math.floor(hold_duration_s / 0.2))
    return {
        "a_acc_rpm_s": round(a_acc, 4),
        "a_dec_rpm_s": round(a_dec, 4),
        "t_ramp1_s": round(t_ramp1, 4),
        "d_ramp1_mm": round(d_ramp1, 4),
        "t_stage1_flat_s": round(t_stage1_flat, 4),
        "d_stage1_flat_mm": round(d_stage1_flat, 4),
        "t_trans_s": round(t_trans, 4),
        "d_trans_mm": round(d_trans, 4),
        "t_stage2_flat_s": round(t_stage2_flat, 4),
        "d_stage2_flat_mm": round(d_stage2_flat, 4),
        "t_brake_s": round(t_brake, 4),
        "d_brake_mm": round(d_brake, 4),
        "hold_duration_s": round(hold_duration_s, 4),
        "hold_distance_mm": round(hold_distance_mm, 4),
        "total_move_s": round(total_move_s, 4),
        "min_releases_in_hold": min_releases_in_hold,
    }


def esp074_duration_budget(
    *,
    capture_seconds: int,
    dispatch_wait_min_s: float,
    internal_rest_prefix_s: float,
    ideal_move_s: float,
    released_rest_target_s: float,
    board_capacity: int = 73728,
    nominal_rate_hz: int = 900,
    conservative_rate_hz: int = 910,
    overhead_s: float = 0.6,
    scale_and_ramp_margin_s: float = 1.5,
) -> dict[str, Any]:
    """Compute exact timing & ESP 0.7.4 ring buffer headroom for a capture."""
    expected_onset_s = dispatch_wait_min_s + internal_rest_prefix_s + overhead_s
    worst_tail_end_s = expected_onset_s + ideal_move_s + scale_and_ramp_margin_s + released_rest_target_s + 0.3
    time_headroom_s = capture_seconds - worst_tail_end_s
    nominal_records = capture_seconds * nominal_rate_hz
    conservative_records = capture_seconds * conservative_rate_hz
    return {
        "capture_seconds": int(capture_seconds),
        "board_capacity_records": int(board_capacity),
        "expected_onset_s": round(expected_onset_s, 3),
        "ideal_move_s": round(ideal_move_s, 3),
        "worst_tail_end_s": round(worst_tail_end_s, 3),
        "time_headroom_s": round(time_headroom_s, 3),
        "nominal_records_900hz": int(nominal_records),
        "conservative_records_910hz": int(conservative_records),
        "nominal_buffer_utilization_pct": round(100.0 * nominal_records / board_capacity, 2),
        "conservative_buffer_utilization_pct": round(100.0 * conservative_records / board_capacity, 2),
        "conservative_record_headroom": int(board_capacity - conservative_records),
        "conservative_time_headroom_s": round((board_capacity - conservative_records) / conservative_rate_hz, 3),
        "within_receiver_70s_cap": capture_seconds <= 70,
        "within_board_capacity": conservative_records <= board_capacity,
        "within_timing_budget": time_headroom_s >= 5.0,
    }


def formal_capture_seconds(rpm: int, dist_mm: int) -> int:
    """Capture duration ensuring raw_prefix >= 8.0s (dispatch >= 8.2s) and tail >= 7.25s."""
    if rpm == 20 and dist_mm == 600:
        return 68
    if rpm == 20 and dist_mm == 200:
        return 42
    return 35


def generate_formal_36legs_rows(*, laser_sign: int = -1) -> list[dict[str, Any]]:
    """Build the 36-leg Block A/B counterbalanced matrix strictly per WS6 preregistration.json."""
    if laser_sign not in (-1, 1):
        raise ValueError("laser_sign must be -1 or +1")
    canonical_cells = [
        (idx, rpm, dist)
        for idx, (rpm, dist) in enumerate(
            ((r, d) for r in ALLOWED_FORMAL_RPMS for d in ALLOWED_FORMAL_DISTS),
            start=1,
        )
    ]
    rows: list[dict[str, Any]] = []
    order = 0

    for block_name, cell_seq in (("A", canonical_cells), ("B", list(reversed(canonical_cells)))):
        for pair_idx, (cell_index, rpm, dist) in enumerate(cell_seq, start=1):
            a_outbound = 1 if (cell_index % 2 == 1) else -1
            outbound = a_outbound if block_name == "A" else -a_outbound
            pair_label = f"B{block_name}_P{pair_idx:02d}"
            round_trip_id = f"RT_B{block_name}_C{cell_index:02d}_S{rpm}_D{dist}"
            half = dist / 2.0
            cap_s = formal_capture_seconds(rpm, dist)
            for leg_num, direction in ((1, outbound), (2, -outbound)):
                order += 1
                slot = f"C27{block_name}{order:02d}_B{block_name}_S{rpm}_D{dist}_L{leg_num}"
                if LEGACY_SLOT_RE.match(slot):
                    raise ValueError(f"Slot {slot} collides with legacy O01-O90 namespace")
                enc_start = -half if direction > 0 else half
                enc_target = half if direction > 0 else -half
                las_start = laser_sign * enc_start
                las_target = laser_sign * enc_target
                rows.append(
                    {
                        "order": order,
                        "slot": slot,
                        "cohort": "ch27_formal_36",
                        "block": block_name,
                        "cell_index": cell_index,
                        "round_trip_id": round_trip_id,
                        "pair": pair_label,
                        "leg": leg_num,
                        "speed_setting_rpm": rpm,
                        "distance_setting_mm": dist,
                        "planned_encoder_direction": direction,
                        "encoder_start_offset_from_center_mm": round(enc_start, 3),
                        "encoder_target_offset_from_center_mm": round(enc_target, 3),
                        "laser_start_offset_from_center_mm": round(las_start, 3),
                        "laser_target_offset_from_center_mm": round(las_target, 3),
                        "acc_raw": 4000,
                        "dec_raw": 6000,
                        "capture_seconds": cap_s,
                        "minimum_raw_prefix_s": 8.0,
                        "minimum_stop_tail_s": 7.25,
                    }
                )
    return rows


def generate_special_6legs_rows(*, laser_sign: int = -1, outer_limit_mm: float = 300.0) -> list[dict[str, Any]]:
    """Build the 6 healthy two-stage speed-change legs (HD±, HX±, HA±) with kinematic check."""
    if laser_sign not in (-1, 1):
        raise ValueError("laser_sign must be -1 or +1")
    rows: list[dict[str, Any]] = []
    order = 0
    for spec in SPECIAL_WAVEFORM_SPECS:
        kin = simulate_two_stage_kinematics(
            v1_rpm=spec["v1_rpm"],
            v2_rpm=spec["v2_rpm"],
            hold_stage=spec["hold_stage"],
            total_distance_mm=spec["total_distance_mm"],
            switch_distance_mm=spec["switch_distance_mm"],
            acc_raw=spec["acc_raw"],
            dec_raw=spec["dec_raw"],
        )
        half = spec["total_distance_mm"] / 2.0
        if half > outer_limit_mm:
            raise ValueError(f"{spec['waveform_id']} half-stroke {half} exceeds outer_limit_mm {outer_limit_mm}")
        if kin["hold_duration_s"] < max(spec["hold_target_s"], 0.4) or kin["min_releases_in_hold"] < 2:
            raise ValueError(f"{spec['waveform_id']} fails kinematic platform verification: {kin}")
        pair_label = f"SP_{spec['waveform_id']}"
        for leg_num, direction, dir_tag in ((1, 1, "POS"), (2, -1, "NEG")):
            order += 1
            slot = f"C27S{order:02d}_{spec['waveform_id']}_{dir_tag}_L{leg_num}"
            if LEGACY_SLOT_RE.match(slot):
                raise ValueError(f"Slot {slot} collides with legacy O01-O90 namespace")
            enc_start = -half if direction > 0 else half
            enc_target = half if direction > 0 else -half
            las_start = laser_sign * enc_start
            las_target = laser_sign * enc_target
            rows.append(
                {
                    "order": order,
                    "slot": slot,
                    "cohort": "ch27_special_6",
                    "waveform_id": spec["waveform_id"],
                    "pair": pair_label,
                    "leg": leg_num,
                    "planned_encoder_direction": direction,
                    "v1_rpm": spec["v1_rpm"],
                    "v2_rpm": spec["v2_rpm"],
                    "hold_stage": spec["hold_stage"],
                    "hold_target_rpm": spec["hold_target_rpm"],
                    "hold_target_s": spec["hold_target_s"],
                    "planned_hold_s": round(kin["hold_duration_s"], 3),
                    "total_distance_mm": round(spec["total_distance_mm"], 3),
                    "switch_distance_mm": round(spec["switch_distance_mm"], 3),
                    "encoder_start_offset_from_center_mm": round(enc_start, 3),
                    "encoder_target_offset_from_center_mm": round(enc_target, 3),
                    "laser_start_offset_from_center_mm": round(las_start, 3),
                    "laser_target_offset_from_center_mm": round(las_target, 3),
                    "acc_raw": spec["acc_raw"],
                    "dec_raw": spec["dec_raw"],
                    "capture_seconds": spec["capture_seconds"],
                    "minimum_raw_prefix_s": 8.0,
                    "minimum_stop_tail_s": 7.25,
                    "platform_abs_tol_rpm": 5.0,
                    "platform_rel_tol": 0.10,
                    "platform_min_hold_s": 0.4,
                    "platform_min_releases": 2,
                }
            )
    return rows


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


@dataclass(frozen=True)
class SiteConfig:
    raw: dict[str, Any]
    source_path: Path | None
    sha256: str
    site_id: str
    home_laser_mm: float
    home_laser_verified_for_current_install: bool
    laser_sign: int
    outer_limit_mm: float
    target_clamp_mm: float
    mm_per_turn: float
    counts_per_rev: int
    ptp_units_per_rev: int
    long_span_ptp: int
    max_stroke_ptp: int
    stroke_center_laser_mm: float
    soft_min_laser_mm: float
    soft_max_laser_mm: float
    safe_span_ptp_min: int
    safe_span_ptp_max: int
    setup_rpm: int
    acc_raw: int
    dec_raw: int
    serial_device: str
    baud: int
    station: int
    timeout_s: float
    write_timeout_s: float
    plc_host: str
    plc_port: int
    plc_ca_cert_path: str
    plc_v2_required: bool
    plc_poll_hz: int
    plc_guard_attempts: int
    plc_guard_max_attempt_s: float
    plc_stale_threshold_ms: float
    plc_utc_bound_ms: float
    plc_rtc_to_commit_bound_ms: float | None
    pi_utc_error_bound_ms: float | None
    esp_bind_ip: str
    esp_bind_port: int
    esp_receiver_script: str
    esp_required_firmware: str
    esp_min_board_capacity: int
    esp_collector_max_s: int
    raw_prefix_min_s: float
    dispatch_wait_min_s: float
    dispatch_wait_max_s: float
    internal_rest_prefix_s: float
    raw_tail_min_s: float
    released_rest_target_s: float
    telemetry_root: str
    datum_dir: str
    calibration_path: str
    retries_per_slot: int
    two_stage_mode: str
    allow_300rpm_requires_low_mid: bool
    reference_gauge: dict[str, Any]

    @property
    def counts_per_unit(self) -> float:
        return self.counts_per_rev / self.ptp_units_per_rev

    @property
    def mm_per_count(self) -> float:
        return self.mm_per_turn / self.counts_per_rev

    @property
    def laser_soft_bounds(self) -> tuple[float, float]:
        return (self.soft_min_laser_mm, self.soft_max_laser_mm)

    @property
    def enc_safe_span_ptp(self) -> tuple[int, int]:
        return (self.safe_span_ptp_min, self.safe_span_ptp_max)


def validate_site_config(
    raw: dict[str, Any],
    *,
    source_path: Path | None = None,
    require_verified_install: bool = True,
) -> SiteConfig:
    """Strictly validate site configuration before any capture or motion."""
    if not isinstance(raw, dict):
        raise SiteConfigError("Site config must be a JSON object")
    if raw.get("schema_version") != SITE_CONFIG_SCHEMA:
        raise SiteConfigError(f"Expected schema_version={SITE_CONFIG_SCHEMA!r}, got {raw.get('schema_version')!r}")
    site_id = raw.get("site_id")
    if not isinstance(site_id, str) or not site_id.strip():
        raise SiteConfigError("site_id must be a non-empty string")

    for section in ("geometry", "serial", "plc", "esp", "timing", "paths", "policy", "reference_gauge"):
        if not isinstance(raw.get(section), dict):
            raise SiteConfigError(f"Missing or invalid section '{section}'")

    g = raw["geometry"]
    s = raw["serial"]
    p = raw["plc"]
    e = raw["esp"]
    t = raw["timing"]
    pa = raw["paths"]
    po = raw["policy"]
    rg = raw["reference_gauge"]

    home_laser_mm = _req(g, "home_laser_mm", "geometry")
    if not _is_num(home_laser_mm):
        raise SiteConfigError("geometry.home_laser_mm must be a finite number")
    home_verified = _req(g, "home_laser_verified_for_current_install", "geometry")
    if not isinstance(home_verified, bool):
        raise SiteConfigError("geometry.home_laser_verified_for_current_install must be a boolean")
    if require_verified_install and not home_verified:
        raise SiteConfigError(
            "geometry.home_laser_verified_for_current_install is False; measure actual home laser "
            "at active DI8 home switch and confirm before running field operations"
        )
    laser_sign = _req(g, "laser_sign", "geometry")
    if not _is_int(laser_sign) or laser_sign not in (-1, 1):
        raise SiteConfigError("geometry.laser_sign must be -1 or +1")
    outer_limit_mm = _req(g, "outer_limit_mm", "geometry")
    if not _is_num(outer_limit_mm) or not (50.0 <= outer_limit_mm <= 320.0):
        raise SiteConfigError("geometry.outer_limit_mm must be in [50.0, 320.0] mm")
    if float(home_laser_mm) <= float(outer_limit_mm) + 100.0:
        raise SiteConfigError("geometry.home_laser_mm must exceed outer_limit_mm + 100 mm")
    target_clamp_mm = _req(g, "target_clamp_mm", "geometry")
    if not _is_num(target_clamp_mm) or not (0.0 < target_clamp_mm <= outer_limit_mm):
        raise SiteConfigError("geometry.target_clamp_mm must be in (0, outer_limit_mm]")
    mm_per_turn = _req(g, "mm_per_turn", "geometry")
    if not _is_num(mm_per_turn) or not (40.0 <= mm_per_turn <= 60.0):
        raise SiteConfigError("geometry.mm_per_turn outside expected stage range [40, 60]")
    counts_per_rev = _req(g, "counts_per_rev", "geometry")
    ptp_units_per_rev = _req(g, "ptp_units_per_rev", "geometry")
    if counts_per_rev != 131072 or ptp_units_per_rev != 10000:
        raise SiteConfigError("geometry counts_per_rev/ptp_units_per_rev must match verified ES3 gear (131072/10000)")
    long_span_ptp = _req(g, "long_span_ptp", "geometry")
    max_stroke_ptp = _req(g, "max_stroke_ptp", "geometry")
    if not _is_int(long_span_ptp) or not (10000 <= long_span_ptp <= 120000):
        raise SiteConfigError("geometry.long_span_ptp must be an int in [10000, 120000]")
    if not _is_int(max_stroke_ptp) or not (long_span_ptp <= max_stroke_ptp <= 2 * long_span_ptp):
        raise SiteConfigError("geometry.max_stroke_ptp must be in [long_span_ptp, 2*long_span_ptp]")

    stroke_center_laser_mm = g.get("stroke_center_laser_mm", home_laser_mm)
    if not _is_num(stroke_center_laser_mm):
        raise SiteConfigError("geometry.stroke_center_laser_mm must be a finite number")
    soft_min_laser_mm = g.get("soft_min_laser_mm", float(home_laser_mm) - float(outer_limit_mm))
    soft_max_laser_mm = g.get("soft_max_laser_mm", float(home_laser_mm) + float(outer_limit_mm))
    if not _is_num(soft_min_laser_mm) or not _is_num(soft_max_laser_mm) or float(soft_min_laser_mm) >= float(soft_max_laser_mm):
        raise SiteConfigError("geometry.soft_min_laser_mm < soft_max_laser_mm required")
    if not (float(soft_min_laser_mm) <= float(home_laser_mm) <= float(soft_max_laser_mm)):
        raise SiteConfigError("geometry.home_laser_mm must lie inside [soft_min_laser_mm, soft_max_laser_mm]")
    if float(stroke_center_laser_mm) - float(outer_limit_mm) < float(soft_min_laser_mm) - 1e-6 or float(stroke_center_laser_mm) + float(outer_limit_mm) > float(soft_max_laser_mm) + 1e-6:
        raise SiteConfigError("Symmetric stroke envelope [stroke_center - outer_limit, stroke_center + outer_limit] exceeds [soft_min_laser_mm, soft_max_laser_mm]")
    safe_span_ptp_min = g.get("safe_span_ptp_min", -int(long_span_ptp))
    safe_span_ptp_max = g.get("safe_span_ptp_max", int(long_span_ptp))
    if not _is_int(safe_span_ptp_min) or not _is_int(safe_span_ptp_max) or not (-120000 <= safe_span_ptp_min < 0 < safe_span_ptp_max <= 120000):
        raise SiteConfigError("geometry.safe_span_ptp_min/max must satisfy -120000 <= min < 0 < max <= 120000")
    setup_rpm = _req(g, "setup_rpm", "geometry")
    acc_raw = _req(g, "acc_raw", "geometry")
    dec_raw = _req(g, "dec_raw", "geometry")
    if not _is_int(setup_rpm) or setup_rpm not in ALLOWED_FORMAL_RPMS:
        raise SiteConfigError(f"geometry.setup_rpm must be in {ALLOWED_FORMAL_RPMS}")
    if not _is_int(acc_raw) or not (500 <= acc_raw <= 20000) or not _is_int(dec_raw) or not (500 <= dec_raw <= 20000):
        raise SiteConfigError("geometry.acc_raw and dec_raw must be ints in [500, 20000]")

    serial_device = _req(s, "serial_device", "serial")
    if not isinstance(serial_device, str) or not serial_device.strip():
        raise SiteConfigError("serial.serial_device must be a non-empty device path")
    baud = _req(s, "baud", "serial")
    station = _req(s, "station", "serial")
    if baud != 57600 or station != 1:
        raise SiteConfigError("ES3 RS-232 bench requires baud=57600 and station=1")
    timeout_s = _req(s, "timeout_s", "serial")
    write_timeout_s = _req(s, "write_timeout_s", "serial")
    if not _is_num(timeout_s) or not (0.02 <= timeout_s <= 1.0) or not _is_num(write_timeout_s) or not (0.02 <= write_timeout_s <= 1.0):
        raise SiteConfigError("serial timeouts must be in [0.02, 1.0] s")

    plc_host = _req(p, "host", "plc")
    plc_port = _req(p, "port", "plc")
    plc_ca = _req(p, "ca_cert_path", "plc")
    plc_v2_required = _req(p, "plc_v2_required", "plc")
    plc_poll_hz = _req(p, "poll_hz", "plc")
    plc_guard_attempts = _req(p, "guard_attempts", "plc")
    plc_guard_max_s = _req(p, "guard_max_attempt_s", "plc")
    plc_stale_ms = _req(p, "stale_threshold_ms", "plc")
    plc_utc_bound_ms = _req(p, "utc_bound_ms", "plc")
    plc_commit_ms = p.get("plc_rtc_to_commit_bound_ms")
    pi_utc_err_ms = p.get("pi_utc_error_bound_ms")
    if not isinstance(plc_host, str) or not plc_host.strip() or not _is_int(plc_port) or not (1 <= plc_port <= 65535):
        raise SiteConfigError("Invalid plc.host or plc.port")
    if not isinstance(plc_ca, str) or not plc_ca.strip():
        raise SiteConfigError("plc.ca_cert_path must be non-empty")
    if not isinstance(plc_v2_required, bool):
        raise SiteConfigError("plc.plc_v2_required must be boolean")
    if not _is_int(plc_poll_hz) or not (1 <= plc_poll_hz <= 20):
        raise SiteConfigError("plc.poll_hz must be in [1, 20]")
    if not _is_int(plc_guard_attempts) or not (1 <= plc_guard_attempts <= 5):
        raise SiteConfigError("plc.guard_attempts must be in [1, 5]")
    if not _is_num(plc_guard_max_s) or not (0.1 <= plc_guard_max_s <= 2.0):
        raise SiteConfigError("plc.guard_max_attempt_s must be in [0.1, 2.0] s (contract max 2.0 s)")
    if not _is_num(plc_stale_ms) or plc_stale_ms <= 0:
        raise SiteConfigError("plc.stale_threshold_ms must be > 0")
    if not _is_num(plc_utc_bound_ms) or plc_utc_bound_ms <= 0:
        raise SiteConfigError("plc.utc_bound_ms must be > 0")
    if plc_commit_ms is not None and (not _is_num(plc_commit_ms) or plc_commit_ms < 0):
        raise SiteConfigError("plc.plc_rtc_to_commit_bound_ms must be None or >= 0")
    if pi_utc_err_ms is not None and (not _is_num(pi_utc_err_ms) or pi_utc_err_ms < 0):
        raise SiteConfigError("plc.pi_utc_error_bound_ms must be None or >= 0")

    esp_bind_ip = _req(e, "bind_ip", "esp")
    esp_bind_port = _req(e, "bind_port", "esp")
    esp_receiver = _req(e, "receiver_script", "esp")
    esp_fw = _req(e, "required_firmware", "esp")
    esp_cap = _req(e, "min_board_capacity", "esp")
    esp_max_s = _req(e, "collector_max_s", "esp")
    if not isinstance(esp_bind_ip, str) or not esp_bind_ip.strip() or not _is_int(esp_bind_port) or not (1 <= esp_bind_port <= 65535):
        raise SiteConfigError("Invalid esp.bind_ip or esp.bind_port")
    if not isinstance(esp_receiver, str) or not esp_receiver.strip():
        raise SiteConfigError("esp.receiver_script must be non-empty")
    if not isinstance(esp_fw, str) or not esp_fw.strip():
        raise SiteConfigError("esp.required_firmware must be non-empty")
    if not _is_int(esp_cap) or esp_cap < 73728:
        raise SiteConfigError("esp.min_board_capacity must be >= 73728 for ESP 0.7.4")
    if not _is_int(esp_max_s) or not (35 <= esp_max_s <= 70):
        raise SiteConfigError("esp.collector_max_s must be in [35, 70]")

    raw_prefix_min_s = _req(t, "raw_prefix_min_s", "timing")
    dispatch_wait_min_s = _req(t, "dispatch_wait_min_s", "timing")
    dispatch_wait_max_s = _req(t, "dispatch_wait_max_s", "timing")
    internal_rest_prefix_s = _req(t, "internal_rest_prefix_s", "timing")
    raw_tail_min_s = _req(t, "raw_tail_min_s", "timing")
    released_rest_target_s = _req(t, "released_rest_target_s", "timing")
    if not _is_num(raw_prefix_min_s) or raw_prefix_min_s < 8.0:
        raise SiteConfigError("timing.raw_prefix_min_s must be >= 8.0 s per Ch27 preregistration")
    if not _is_num(dispatch_wait_min_s) or dispatch_wait_min_s < 8.2:
        raise SiteConfigError("timing.dispatch_wait_min_s must be >= 8.2 s to enforce >= 8.0 s raw prefix")
    if not _is_num(dispatch_wait_max_s) or dispatch_wait_max_s <= dispatch_wait_min_s + 0.2:
        raise SiteConfigError("timing.dispatch_wait_max_s must exceed dispatch_wait_min_s + 0.2 s")
    if not _is_num(internal_rest_prefix_s) or not (1.0 <= internal_rest_prefix_s <= 5.0):
        raise SiteConfigError("timing.internal_rest_prefix_s must be in [1.0, 5.0] s")
    if not _is_num(raw_tail_min_s) or raw_tail_min_s < 7.25:
        raise SiteConfigError("timing.raw_tail_min_s must be >= 7.25 s per Ch27 preregistration")
    if not _is_num(released_rest_target_s) or released_rest_target_s < raw_tail_min_s + 0.25:
        raise SiteConfigError("timing.released_rest_target_s must exceed raw_tail_min_s + 0.25 s")

    telemetry_root = _req(pa, "telemetry_root", "paths")
    datum_dir = _req(pa, "datum_dir", "paths")
    cal_path = _req(pa, "calibration_path", "paths")
    for k_name, v in (("telemetry_root", telemetry_root), ("datum_dir", datum_dir), ("calibration_path", cal_path)):
        if not isinstance(v, str) or not v.strip():
            raise SiteConfigError(f"paths.{k_name} must be non-empty")

    retries_per_slot = _req(po, "retries_per_slot", "policy")
    two_stage_mode = _req(po, "two_stage_mode", "policy")
    allow_300_req = _req(po, "allow_300rpm_requires_low_mid", "policy")
    if not _is_int(retries_per_slot) or not (0 <= retries_per_slot <= 1):
        raise SiteConfigError("policy.retries_per_slot must be 0 or 1 per WS6 preregistration")
    if two_stage_mode not in ("unverified", "ptp_live_rpm", "jog_guarded"):
        raise SiteConfigError("policy.two_stage_mode must be 'unverified', 'ptp_live_rpm', or 'jog_guarded'")
    if not isinstance(allow_300_req, bool):
        raise SiteConfigError("policy.allow_300rpm_requires_low_mid must be boolean")

    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return SiteConfig(
        raw=raw,
        source_path=source_path,
        sha256=digest,
        site_id=site_id.strip(),
        home_laser_mm=float(home_laser_mm),
        home_laser_verified_for_current_install=home_verified,
        laser_sign=int(laser_sign),
        outer_limit_mm=float(outer_limit_mm),
        target_clamp_mm=float(target_clamp_mm),
        mm_per_turn=float(mm_per_turn),
        counts_per_rev=int(counts_per_rev),
        ptp_units_per_rev=int(ptp_units_per_rev),
        long_span_ptp=int(long_span_ptp),
        max_stroke_ptp=int(max_stroke_ptp),
        stroke_center_laser_mm=float(stroke_center_laser_mm),
        soft_min_laser_mm=float(soft_min_laser_mm),
        soft_max_laser_mm=float(soft_max_laser_mm),
        safe_span_ptp_min=int(safe_span_ptp_min),
        safe_span_ptp_max=int(safe_span_ptp_max),
        setup_rpm=int(setup_rpm),
        acc_raw=int(acc_raw),
        dec_raw=int(dec_raw),
        serial_device=serial_device,
        baud=int(baud),
        station=int(station),
        timeout_s=float(timeout_s),
        write_timeout_s=float(write_timeout_s),
        plc_host=plc_host,
        plc_port=int(plc_port),
        plc_ca_cert_path=plc_ca,
        plc_v2_required=plc_v2_required,
        plc_poll_hz=int(plc_poll_hz),
        plc_guard_attempts=int(plc_guard_attempts),
        plc_guard_max_attempt_s=float(plc_guard_max_s),
        plc_stale_threshold_ms=float(plc_stale_ms),
        plc_utc_bound_ms=float(plc_utc_bound_ms),
        plc_rtc_to_commit_bound_ms=None if plc_commit_ms is None else float(plc_commit_ms),
        pi_utc_error_bound_ms=None if pi_utc_err_ms is None else float(pi_utc_err_ms),
        esp_bind_ip=esp_bind_ip,
        esp_bind_port=int(esp_bind_port),
        esp_receiver_script=esp_receiver,
        esp_required_firmware=esp_fw,
        esp_min_board_capacity=int(esp_cap),
        esp_collector_max_s=int(esp_max_s),
        raw_prefix_min_s=float(raw_prefix_min_s),
        dispatch_wait_min_s=float(dispatch_wait_min_s),
        dispatch_wait_max_s=float(dispatch_wait_max_s),
        internal_rest_prefix_s=float(internal_rest_prefix_s),
        raw_tail_min_s=float(raw_tail_min_s),
        released_rest_target_s=float(released_rest_target_s),
        telemetry_root=telemetry_root,
        datum_dir=datum_dir,
        calibration_path=cal_path,
        retries_per_slot=int(retries_per_slot),
        two_stage_mode=two_stage_mode,
        allow_300rpm_requires_low_mid=allow_300_req,
        reference_gauge=dict(rg),
    )


def load_site_config(path: str | Path, *, require_verified_install: bool = True) -> SiteConfig:
    p = Path(path)
    if not p.is_file():
        raise SiteConfigError(f"Site config file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    return validate_site_config(raw, source_path=p.resolve(), require_verified_install=require_verified_install)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Validate Ch27 site config or regenerate Ch27 design CSVs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("validate")
    sv.add_argument("--site-config", type=Path, required=True)
    sv.add_argument("--allow-unverified", action="store_true")
    sg = sub.add_parser("generate-csvs")
    sg.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    sg.add_argument("--laser-sign", type=int, choices=(-1, 1), default=-1)
    args = ap.parse_args()
    if args.cmd == "validate":
        cfg = load_site_config(args.site_config, require_verified_install=not args.allow_unverified)
        print(json.dumps({"valid": True, "site_id": cfg.site_id, "sha256": cfg.sha256}, indent=2))
    elif args.cmd == "generate-csvs":
        formal = generate_formal_36legs_rows(laser_sign=args.laser_sign)
        special = generate_special_6legs_rows(laser_sign=args.laser_sign)
        write_csv(args.out_dir / "ch27_formal_36legs.csv", FORMAL_CSV_COLS, formal)
        write_csv(args.out_dir / "ch27_special_6legs.csv", SPECIAL_CSV_COLS, special)
        print(json.dumps({"formal_rows": len(formal), "special_rows": len(special)}, indent=2))
