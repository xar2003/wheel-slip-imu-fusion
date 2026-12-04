#!/usr/bin/env python3
"""Ch27 unified ledger and scheduler for Formal 36-leg and Special 6-leg tracks.

Clean standalone successor to long_route.py (never modifies legacy scripts):
  - Completely eliminates hardcoded HOME_LASER_MM via ch27_site_config.json
  - Manages two strictly independent ledgers:
      * --track formal  -> formal_ledger.json  (36 legs, Block A/B counterbalanced)
      * --track special -> special_ledger.json (6 healthy two-stage legs: HD±, HX±, HA±)
  - Enforces raw_prefix_min_s >= 8.0 s (dispatch wait >= 8.2 s), raw_tail_min_s >= 7.25 s,
    PLC V2 atomic capture, and ESP 0.7.4 buffer capacity budgets
  - Enforces retries_per_slot = 1 (max 2 attempts), permanently retaining all attempts and
    failure reasons without ever shrinking the planned denominator
  - Exposes optional --shadow-receipt-hook for same-Pi-boot T1 outer interlock receipts
    (records online_receipts_recorded=false when unattached)
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable

from ch27_es3_protocol import (
    BenchError,
    ClockSource,
    DEFAULT_CLOCK,
    ENCODER,
    GuardedRig,
    RestWindow,
    TimedDrive,
    acquire_serial_flock,
    feedback,
    identity_and_config,
    load_matching_calibration,
    move_single_ptp,
    open_ch340_port,
    pi_boot_id,
    require_test_config,
    save_json,
    verify_datum_file,
)
from ch27_qc import (
    QCError,
    classify_attempt_motion,
    evaluate_ch27_trial,
    extract_stationary_setup_bias,
)
from ch27_site_config import (
    ALLOWED_FORMAL_DISTS,
    ALLOWED_FORMAL_RPMS,
    FORMAL_CSV_COLS,
    LEGACY_SLOT_RE,
    SPECIAL_CSV_COLS,
    SiteConfig,
    esp074_duration_budget,
    load_site_config,
    simulate_two_stage_kinematics,
)
from ch27_two_stage_motion import TWO_STAGE_MODES, execute_two_stage_motion, plan_two_stage_leg

HERE = Path(__file__).resolve().parent
CAPTURE_V2_SCRIPT = HERE / "ch27_capture_v2.py"


class StartAck:
    """Incrementally scans ESP wire.jsonl for the live @REC1 B RECORDING ack."""

    def __init__(self) -> None:
        self.offset = 0
        self.pending = bytearray()

    def find(self, raw_dir: Path) -> dict[str, Any] | None:
        matches = list(Path(raw_dir).glob("imu/*/wire.jsonl"))
        if len(matches) != 1:
            return None
        with matches[0].open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                packet = json.loads(line)
                if packet.get("direction") == "disconnect":
                    self.pending.clear()
                    continue
                if packet.get("direction") != "rx":
                    continue
                self.pending.extend(bytes.fromhex(packet["hex"]))
                while b"\n" in self.pending:
                    msg_bytes, _, self.pending = self.pending.partition(b"\n")
                    msg = json.loads(msg_bytes)
                    if msg.get("op") == "B" and msg.get("ok") and msg.get("capture", {}).get("state") == "RECORDING":
                        return {
                            "pi_ack_ns": int(packet["pc_monotonic_ns"]),
                            "esp_boot": msg["boot_id"],
                            "nonce": msg["nonce"],
                        }
        return None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_formal_design(csv_path: Path, cfg: SiteConfig) -> tuple[dict[str, Any], ...]:
    """Load and strictly verify the 36-leg Block A/B counterbalanced Ch27 formal matrix."""
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or any(c not in reader.fieldnames for c in FORMAL_CSV_COLS):
            raise ValueError("Formal 36-leg CSV missing required columns")
        raw_rows = list(reader)

    if len(raw_rows) != 36:
        raise ValueError(f"Formal Ch27 matrix must have exactly 36 legs, got {len(raw_rows)}")

    legs: list[dict[str, Any]] = []
    seen_slots: set[str] = set()
    seen_orders: set[int] = set()
    pair_map: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for r in raw_rows:
        order = int(r["order"])
        slot = r["slot"].strip()
        block = r["block"].strip()
        cell_idx = int(r["cell_index"])
        rt_id = r["round_trip_id"].strip()
        pair = r["pair"].strip()
        leg_num = int(r["leg"])
        rpm = int(r["speed_setting_rpm"])
        dist = int(r["distance_setting_mm"])
        cdir = int(r["planned_encoder_direction"])
        enc_s = float(r["encoder_start_offset_from_center_mm"])
        enc_t = float(r["encoder_target_offset_from_center_mm"])
        acc = int(r["acc_raw"])
        dec = int(r["dec_raw"])
        secs = int(r["capture_seconds"])
        min_pre = float(r["minimum_raw_prefix_s"])
        min_tail = float(r["minimum_stop_tail_s"])

        if order in seen_orders or not (1 <= order <= 36):
            raise ValueError(f"Invalid/duplicate order {order}")
        seen_orders.add(order)
        if slot in seen_slots or LEGACY_SLOT_RE.match(slot):
            raise ValueError(f"Invalid or legacy-colliding slot {slot!r}")
        seen_slots.add(slot)
        if block not in ("A", "B") or not (1 <= cell_idx <= 9) or leg_num not in (1, 2):
            raise ValueError(f"Invalid block/cell/leg at slot {slot}")
        if rpm not in ALLOWED_FORMAL_RPMS or dist not in ALLOWED_FORMAL_DISTS or cdir not in (-1, 1):
            raise ValueError(f"Out-of-grid formal parameters at slot {slot}")
        if abs(enc_s) > cfg.outer_limit_mm or abs(enc_t) > cfg.outer_limit_mm or abs(abs(enc_t - enc_s) - dist) > 0.5:
            raise ValueError(f"Invalid encoder offsets at slot {slot}")
        if (enc_t - enc_s) * cdir <= 0:
            raise ValueError(f"Encoder offset sign contradicts planned_encoder_direction at slot {slot}")
        if min_pre < cfg.raw_prefix_min_s or min_tail < cfg.raw_tail_min_s:
            raise ValueError(f"Prefix/tail below site config minimums at slot {slot}")

        las_s = cfg.laser_sign * enc_s
        las_t = cfg.laser_sign * enc_t
        ideal_s = dist / cfg.mm_per_turn * 60.0 / rpm
        budget = esp074_duration_budget(
            capture_seconds=secs,
            dispatch_wait_min_s=cfg.dispatch_wait_min_s,
            internal_rest_prefix_s=cfg.internal_rest_prefix_s,
            ideal_move_s=ideal_s,
            released_rest_target_s=cfg.released_rest_target_s,
            board_capacity=cfg.esp_min_board_capacity,
        )
        if not (budget["within_receiver_70s_cap"] and budget["within_board_capacity"] and budget["within_timing_budget"]):
            raise ValueError(f"Duration budget violation at {slot}: {budget}")

        item = {
            "slot": slot,
            "order": order,
            "cohort": "ch27_formal_36",
            "track": "formal",
            "block": block,
            "cell_index": cell_idx,
            "round_trip_id": rt_id,
            "pair": pair,
            "leg": leg_num,
            "profile": f"C27_{rpm}_{dist}",
            "speed_setting_rpm": rpm,
            "distance_setting_mm": dist,
            "command_direction": cdir,
            "planned_encoder_direction": cdir,
            "encoder_start_offset_from_center_mm": enc_s,
            "encoder_target_offset_from_center_mm": enc_t,
            "nominal_start_laser_mm": round(cfg.stroke_center_laser_mm + las_s, 4),
            "nominal_target_laser_mm": round(cfg.stroke_center_laser_mm + las_t, 4),
            "command_start_laser_mm": round(cfg.stroke_center_laser_mm + las_s, 4),
            "command_target_laser_mm": round(cfg.stroke_center_laser_mm + las_t, 4),
            "acc_raw": acc,
            "dec_raw": dec,
            "seconds": secs,
            "ideal_move_s": round(ideal_s, 3),
            "requires_fw_074": secs > 35,
            "minimum_raw_prefix_s": min_pre,
            "minimum_stop_tail_s": min_tail,
            "is_setup": False,
            "is_special_two_stage": False,
            "duration_budget": budget,
        }
        legs.append(item)
        pair_map.setdefault((block, pair), []).append(item)

    legs.sort(key=lambda x: x["order"])

    # Verify exact Block A / Block B counterbalancing rules from WS6 preregistration.json
    block_a_l1 = [x for x in legs if x["block"] == "A" and x["leg"] == 1]
    block_b_l1 = [x for x in legs if x["block"] == "B" and x["leg"] == 1]
    if [x["cell_index"] for x in block_a_l1] != list(range(1, 10)):
        raise ValueError("Block A must execute canonical cells 1..9 in ascending speed/distance order")
    if [x["cell_index"] for x in block_b_l1] != list(range(9, 0, -1)):
        raise ValueError("Block B must be exact reverse cell order (9..1) of Block A")
    a_dir_by_cell = {x["cell_index"]: x["command_direction"] for x in block_a_l1}
    b_dir_by_cell = {x["cell_index"]: x["command_direction"] for x in block_b_l1}
    for ci in range(1, 10):
        expected_a = 1 if ci % 2 == 1 else -1
        if a_dir_by_cell[ci] != expected_a:
            raise ValueError(f"Block A cell {ci} outbound direction must be {expected_a}")
        if b_dir_by_cell[ci] != -expected_a:
            raise ValueError(f"Block B cell {ci} outbound direction must negate Block A ({-expected_a})")

    if len(pair_map) != 18:
        raise ValueError(f"Expected 18 round-trip pairs, found {len(pair_map)}")
    for pk, pair_legs in pair_map.items():
        if len(pair_legs) != 2 or {x["leg"] for x in pair_legs} != {1, 2}:
            raise ValueError(f"Incomplete formal pair {pk}")
        l1, l2 = sorted(pair_legs, key=lambda x: x["leg"])
        if l1["command_direction"] != -l2["command_direction"] or l1["speed_setting_rpm"] != l2["speed_setting_rpm"] or l1["distance_setting_mm"] != l2["distance_setting_mm"]:
            raise ValueError(f"Pair {pk} L1/L2 mismatch")
    return tuple(legs)


def load_special_design(csv_path: Path, cfg: SiteConfig) -> tuple[dict[str, Any], ...]:
    """Load and strictly verify the 6-leg healthy two-stage special track (HD±, HX±, HA±)."""
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or any(c not in reader.fieldnames for c in SPECIAL_CSV_COLS):
            raise ValueError("Special 6-leg CSV missing required columns")
        raw_rows = list(reader)

    if len(raw_rows) != 6:
        raise ValueError(f"Special track must have 6 legs (HD±, HX±, HA±), got {len(raw_rows)}")

    legs: list[dict[str, Any]] = []
    seen_slots: set[str] = set()
    for r in raw_rows:
        order = int(r["order"])
        slot = r["slot"].strip()
        wf = r["waveform_id"].strip()
        pair = r["pair"].strip()
        leg_num = int(r["leg"])
        cdir = int(r["planned_encoder_direction"])
        v1 = int(r["v1_rpm"])
        v2 = int(r["v2_rpm"])
        hold_stage = r["hold_stage"].strip()
        hold_rpm = int(r["hold_target_rpm"])
        hold_target_s = float(r["hold_target_s"])
        total_mm = float(r["total_distance_mm"])
        switch_mm = float(r["switch_distance_mm"])
        enc_s = float(r["encoder_start_offset_from_center_mm"])
        enc_t = float(r["encoder_target_offset_from_center_mm"])
        acc = int(r["acc_raw"])
        dec = int(r["dec_raw"])
        secs = int(r["capture_seconds"])
        min_pre = float(r["minimum_raw_prefix_s"])
        min_tail = float(r["minimum_stop_tail_s"])

        if slot in seen_slots or LEGACY_SLOT_RE.match(slot):
            raise ValueError(f"Invalid or colliding special slot {slot!r}")
        seen_slots.add(slot)
        if wf not in ("HD", "HX", "HA") or cdir not in (-1, 1) or leg_num not in (1, 2):
            raise ValueError(f"Invalid special leg specification at {slot}")
        if abs(enc_s) > cfg.outer_limit_mm or abs(enc_t) > cfg.outer_limit_mm:
            raise ValueError(f"Special leg {slot} exceeds +/-{cfg.outer_limit_mm} mm envelope")
        kin = simulate_two_stage_kinematics(
            v1_rpm=v1,
            v2_rpm=v2,
            hold_stage=hold_stage,
            total_distance_mm=total_mm,
            switch_distance_mm=switch_mm,
            acc_raw=acc,
            dec_raw=dec,
            mm_per_turn=cfg.mm_per_turn,
        )
        if kin["hold_duration_s"] < float(r["platform_min_hold_s"]) or kin["min_releases_in_hold"] < int(r["platform_min_releases"]):
            raise ValueError(f"Special leg {slot} fails kinematic platform verification: {kin}")

        las_s = cfg.laser_sign * enc_s
        las_t = cfg.laser_sign * enc_t
        budget = esp074_duration_budget(
            capture_seconds=secs,
            dispatch_wait_min_s=cfg.dispatch_wait_min_s,
            internal_rest_prefix_s=cfg.internal_rest_prefix_s,
            ideal_move_s=kin["total_move_s"],
            released_rest_target_s=cfg.released_rest_target_s,
            board_capacity=cfg.esp_min_board_capacity,
        )
        legs.append(
            {
                "slot": slot,
                "order": order,
                "cohort": "ch27_special_6",
                "track": "special",
                "waveform_id": wf,
                "pair": pair,
                "leg": leg_num,
                "profile": f"SP_{wf}",
                "speed_setting_rpm": max(v1, v2),
                "distance_setting_mm": total_mm,
                "v1_rpm": v1,
                "v2_rpm": v2,
                "hold_stage": hold_stage,
                "hold_target_rpm": hold_rpm,
                "hold_target_s": hold_target_s,
                "total_distance_mm": total_mm,
                "switch_distance_mm": switch_mm,
                "command_direction": cdir,
                "planned_encoder_direction": cdir,
                "encoder_start_offset_from_center_mm": enc_s,
                "encoder_target_offset_from_center_mm": enc_t,
                "nominal_start_laser_mm": round(cfg.stroke_center_laser_mm + las_s, 4),
                "nominal_target_laser_mm": round(cfg.stroke_center_laser_mm + las_t, 4),
                "command_start_laser_mm": round(cfg.stroke_center_laser_mm + las_s, 4),
                "command_target_laser_mm": round(cfg.stroke_center_laser_mm + las_t, 4),
                "acc_raw": acc,
                "dec_raw": dec,
                "seconds": secs,
                "ideal_move_s": round(kin["total_move_s"], 3),
                "requires_fw_074": secs > 35,
                "minimum_raw_prefix_s": min_pre,
                "minimum_stop_tail_s": min_tail,
                "platform_abs_tol_rpm": float(r["platform_abs_tol_rpm"]),
                "platform_rel_tol": float(r["platform_rel_tol"]),
                "platform_min_hold_s": float(r["platform_min_hold_s"]),
                "platform_min_releases": int(r["platform_min_releases"]),
                "is_setup": False,
                "is_special_two_stage": True,
                "kinematics": kin,
                "duration_budget": budget,
            }
        )

    legs.sort(key=lambda x: x["order"])
    expected_seq = [("HD", 1), ("HD", -1), ("HX", 1), ("HX", -1), ("HA", 1), ("HA", -1)]
    if [(x["waveform_id"], x["command_direction"]) for x in legs] != expected_seq:
        raise ValueError("Special track order must be HD+, HD-, HX+, HX-, HA+, HA-")
    return tuple(legs)


def read_live_stationary_laser_v2(
    laser_path: Path,
    min_pi_ns: int,
    now_ns: int,
    *,
    require_v2: bool = True,
    min_rows: int = 5,
    max_stale_s: float = 1.0,
    max_span_mm: float = 0.5,
) -> tuple[float, list[dict[str, Any]]]:
    p = Path(laser_path)
    if not p.is_file():
        raise RuntimeError("Laser file absent before dispatch")
    valid: list[tuple[int, float]] = []
    with p.open("rb") as fh:
        for line in fh:
            if not line.endswith(b"\n"):
                break
            r = json.loads(line)
            if require_v2 and (r.get("schema") != 2 or not r.get("guard_passed") or r.get("consistency_ok") is not True):
                continue
            if not r.get("field_errors") and r.get("quality_flags_clear") and r.get("distance_mm") is not None:
                d = float(r["distance_mm"])
                if math.isfinite(d) and int(r["pi_response_ns"]) >= min_pi_ns:
                    valid.append((int(r["pi_response_ns"]), d))
    if len(valid) < min_rows:
        raise RuntimeError(f"Need >={min_rows} clean {'V2 ' if require_v2 else ''}laser rows before dispatch, found {len(valid)}")
    latest = valid[-min_rows:]
    if now_ns - latest[-1][0] > int(max_stale_s * 1e9):
        raise RuntimeError("Latest clean laser reading is stale")
    ds = [d for _, d in latest]
    if max(ds) - min(ds) > max_span_mm:
        raise RuntimeError(f"Laser not stationary before dispatch (span {max(ds) - min(ds):.3f} mm)")
    return statistics.median(ds), [{"pi_response_ns": t, "distance_mm": d} for t, d in latest]


def compute_safe_delta(leg: dict[str, Any], cur_laser_mm: float, cur_enc: int, origin: dict[str, Any], cfg: SiteConfig) -> dict[str, Any]:
    """Compute non-accumulated PTP delta from live stationary laser using parameterized SiteConfig."""
    if leg.get("is_special_two_stage") and not leg.get("is_setup"):
        return plan_two_stage_leg(leg, cur_laser_mm, cur_enc, origin, cfg)

    origin_enc = int(origin["encoder_pulses"])
    home = cfg.home_laser_mm
    soft_lo, soft_hi = cfg.laser_soft_bounds
    lsign = cfg.laser_sign
    if not (soft_lo - 5.0 <= cur_laser_mm <= soft_hi + 5.0):
        raise ValueError(f"Live laser {cur_laser_mm:.3f} mm outside physical soft travel band [{soft_lo:.2f}, {soft_hi:.2f}]")
    target_mm = float(leg["command_target_laser_mm"])
    if not (soft_lo <= target_mm <= soft_hi):
        raise ValueError(f"Target laser {target_mm:.3f} mm outside soft limit band [{soft_lo:.2f}, {soft_hi:.2f}]")
    exp_laser = home + lsign * ((cur_enc - origin_enc) * cfg.mm_per_count)
    xcheck_tol = max(15.0, 0.03 * abs(cur_laser_mm - home) + 8.0)
    if abs(cur_laser_mm - exp_laser) > xcheck_tol:
        raise ValueError(f"Laser {cur_laser_mm:.3f} mm disagrees with encoder {exp_laser:.3f} mm (tol {xcheck_tol:.1f})")

    delta_mm_es3 = lsign * (target_mm - cur_laser_mm)
    if leg["is_setup"]:
        if abs(delta_mm_es3) < 2.0:
            return {"needed": False, "cur_laser_mm": round(cur_laser_mm, 4), "target_laser_mm": target_mm}
        cdir = 1 if delta_mm_es3 > 0 else -1
    else:
        start_mm = float(leg["command_start_laser_mm"])
        if abs(cur_laser_mm - start_mm) > 12.0:
            raise ValueError(f"Run setup first: live laser {cur_laser_mm:.3f} mm != required start {start_mm:.3f} mm")
        cdir = int(leg["command_direction"])
        if delta_mm_es3 * cdir <= 0:
            raise ValueError("Computed delta contradicts planned_encoder_direction")
        nom_d = float(leg["distance_setting_mm"])
        if not (max(30.0, nom_d - 30.0) <= abs(delta_mm_es3) <= nom_d + 20.0):
            raise ValueError(f"Computed stroke {abs(delta_mm_es3):.2f} mm incompatible with nominal {nom_d} mm")

    delta_ptp = int(round(delta_mm_es3 * cfg.ptp_units_per_rev / cfg.mm_per_turn))
    if abs(delta_ptp) > cfg.max_stroke_ptp:
        raise ValueError("Computed delta_ptp exceeds hard stroke cap")
    projected_enc = cur_enc + round(delta_ptp * cfg.counts_per_unit)
    span_lo, span_hi = cfg.enc_safe_span_ptp
    enc_lo = origin_enc + round(span_lo * cfg.counts_per_unit)
    enc_hi = origin_enc + round(span_hi * cfg.counts_per_unit)
    in_bounds = enc_lo <= projected_enc <= enc_hi
    moving_inward = (projected_enc > cur_enc and cur_enc < enc_lo) or (projected_enc < cur_enc and cur_enc > enc_hi)
    if not in_bounds and not moving_inward:
        raise ValueError(f"Projected encoder {projected_enc} exceeds authorized soft envelope [{enc_lo}, {enc_hi}] around physical datum")

    return {
        "needed": True,
        "command_direction": cdir,
        "delta_ptp": delta_ptp,
        "delta_mm_es3": round(delta_mm_es3, 4),
        "cur_laser_mm": round(cur_laser_mm, 4),
        "nominal_target_laser_mm": leg.get("nominal_target_laser_mm", target_mm),
        "command_target_laser_mm": target_mm,
        "cur_enc": int(cur_enc),
        "projected_enc": int(projected_enc),
        "expected_cur_laser_mm": round(exp_laser, 4),
        "laser_minus_expected_mm": round(cur_laser_mm - exp_laser, 4),
    }


def _ledger_path(cohort_dir: Path, track: str) -> Path:
    if track not in ("formal", "special"):
        raise ValueError(f"Unknown track {track!r}; expected 'formal' or 'special'")
    return Path(cohort_dir) / f"{track}_ledger.json"


def init_ledger(
    cohort_dir: Path,
    track: str,
    cfg: SiteConfig,
    design_csv: Path,
    datum: str,
    *,
    prior_bias: Path | None = None,
) -> dict[str, Any]:
    """Initialize an isolated Ch27 ledger (formal 36-leg or special 6-leg)."""
    cdir = Path(cohort_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    lpath = _ledger_path(cdir, track)
    if lpath.exists():
        return json.loads(lpath.read_bytes())

    legs = load_formal_design(design_csv, cfg) if track == "formal" else load_special_design(design_csv, cfg)
    ledger = {
        "schema_version": "ch27_ledger_v1",
        "track": track,
        "state": "ready",
        "pause_reason": None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "site_id": cfg.site_id,
        "site_config_sha256": cfg.sha256,
        "datum": datum,
        "design_csv": str(Path(design_csv).resolve()),
        "design_csv_sha256": _file_sha256(design_csv),
        "home_laser_mm": cfg.home_laser_mm,
            "stroke_center_laser_mm": cfg.stroke_center_laser_mm,
            "soft_min_laser_mm": cfg.soft_min_laser_mm,
            "soft_max_laser_mm": cfg.soft_max_laser_mm,
        "laser_sign": cfg.laser_sign,
        "outer_limit_mm": cfg.outer_limit_mm,
        "long_span_ptp": cfg.long_span_ptp,
        "raw_prefix_min_s": cfg.raw_prefix_min_s,
        "dispatch_wait_min_s": cfg.dispatch_wait_min_s,
        "raw_tail_min_s": cfg.raw_tail_min_s,
        "plc_v2_required": cfg.plc_v2_required,
        "retries_per_slot": cfg.retries_per_slot,
        "max_attempts_per_slot": 1 + cfg.retries_per_slot,
        "active_bias_file": str(prior_bias) if prior_bias else None,
        "setup_history": [],
        "resume_history": [],
        "slots": {
            g["slot"]: {
                "status": "not_run",
                "closure_category": None,
                "next_attempt": 1,
                "retries_used": 0,
                "completed_dir": None,
                "attempts": [],
                "plan": g,
            }
            for g in legs
        },
        "order": [g["slot"] for g in legs],
    }
    save_json(lpath, ledger)
    return ledger


def _low_mid_verified(ledger: dict[str, Any]) -> bool:
    done_rpms = {
        v["plan"]["speed_setting_rpm"]
        for v in ledger["slots"].values()
        if v["status"] == "recorded"
    }
    return 20 in done_rpms and 150 in done_rpms


def select_next_leg(
    ledger: dict[str, Any],
    cfg: SiteConfig,
    requested_slot: str | None = None,
    *,
    allow_300rpm: bool = False,
) -> dict[str, Any]:
    if ledger["state"] != "ready":
        raise RuntimeError(f"Cohort paused ({ledger['state']}): {ledger.get('pause_reason')}")
    max_attempts = int(ledger.get("max_attempts_per_slot", 1 + cfg.retries_per_slot))

    def _runnable(slot_name: str) -> bool:
        srec = ledger["slots"][slot_name]
        return srec["status"] != "recorded" and srec["next_attempt"] <= max_attempts

    nxt = next((s for s in ledger["order"] if _runnable(s)), None)
    if nxt is None:
        raise RuntimeError("No remaining runnable slots in this ledger")

    chosen = nxt
    if requested_slot is not None:
        if requested_slot not in ledger["slots"]:
            raise ValueError(f"Unknown slot: {requested_slot}")
        srec = ledger["slots"][requested_slot]
        if srec["status"] == "recorded":
            raise RuntimeError(f"Slot already recorded: {requested_slot}")
        if srec["next_attempt"] > max_attempts:
            raise RuntimeError(
                f"Slot {requested_slot} exhausted retry budget ({cfg.retries_per_slot} retry allowed; "
                f"{len(srec['attempts'])} attempts recorded)"
            )
        if requested_slot != nxt:
            raise RuntimeError(f"Must complete or close {nxt} before {requested_slot}")
        chosen = requested_slot

    leg = ledger["slots"][chosen]["plan"]
    if (
        ledger["track"] == "formal"
        and leg["speed_setting_rpm"] == 300
        and cfg.allow_300rpm_requires_low_mid
        and not (allow_300rpm or _low_mid_verified(ledger))
    ):
        raise RuntimeError(
            f"300 rpm leg {chosen} blocked until 20 and 150 rpm legs are verified (or pass --allow-300rpm)"
        )
    if leg["seconds"] > cfg.esp_collector_max_s:
        raise RuntimeError(f"{chosen} needs {leg['seconds']}s (> collector_max_s={cfg.esp_collector_max_s})")
    return leg


def build_setup_leg(target_leg: dict[str, Any], cfg: SiteConfig) -> dict[str, Any]:
    return {
        "slot": f"SETUP_FOR_{target_leg['slot']}",
        "cohort": target_leg["cohort"],
        "track": target_leg["track"],
        "profile": f"SETUP_{cfg.setup_rpm}",
        "speed_setting_rpm": cfg.setup_rpm,
        "distance_setting_mm": None,
        "command_direction": None,
        "command_target_laser_mm": target_leg["command_start_laser_mm"],
        "nominal_target_laser_mm": target_leg["nominal_start_laser_mm"],
        "acc_raw": cfg.acc_raw,
        "dec_raw": cfg.dec_raw,
        "seconds": 35,
        "ideal_move_s": 6.0,
        "requires_fw_074": False,
        "minimum_raw_prefix_s": 2.6,
        "minimum_stop_tail_s": cfg.raw_tail_min_s,
        "is_setup": True,
        "is_special_two_stage": False,
    }


def _verify_esp_074_live(raw_dir: Path, cfg: SiteConfig) -> None:
    matches = list(Path(raw_dir).glob("imu/*/summary.json"))
    if len(matches) != 1:
        raise RuntimeError("Cannot verify ESP 0.7.4 summary before long dispatch")
    doc = json.loads(matches[0].read_bytes())
    ver = doc.get("hello", {}).get("version")
    cap = doc.get("baseline", {}).get("capture", {}).get("capacity", 0)
    if ver != cfg.esp_required_firmware or not isinstance(cap, int) or cap < cfg.esp_min_board_capacity:
        raise RuntimeError(
            f"Long >35s leg requires live ESP {cfg.esp_required_firmware} (cap>={cfg.esp_min_board_capacity}), "
            f"got version={ver!r} capacity={cap!r}"
        )


class Ch27ServoClient:
    """In-process native Pi RS-232 servo client supporting formal single-stage & special two-stage moves."""

    is_native_pi_clock = True

    def __init__(
        self,
        jobs_dir: Path,
        cfg: SiteConfig,
        valid_slots: set[str],
        *,
        port_factory: Callable[[], Any] | None = None,
        clock: ClockSource = DEFAULT_CLOCK,
        boot_id: str | None = None,
    ):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.valid_slots = set(valid_slots)
        self.datum_dir = Path(cfg.datum_dir)
        self.datum_dir.mkdir(parents=True, exist_ok=True)
        self.port_factory = port_factory
        self.clock = clock
        self.pi_boot = boot_id or pi_boot_id()
        self.session = uuid.uuid4().hex
        self._unlock = acquire_serial_flock(self.datum_dir)
        self.lock = threading.Lock()
        self.status_io = threading.Lock()
        self.io = threading.Lock()
        self.active: str | None = None
        self.last: dict[str, Any] | None = None
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None

    def _open_port(self) -> Any:
        if self.port_factory is not None:
            return self.port_factory()
        return open_ch340_port(
            self.cfg.serial_device,
            baud=self.cfg.baud,
            timeout=self.cfg.timeout_s,
            write_timeout=self.cfg.write_timeout_s,
        )

    def close(self) -> None:
        w = self.worker
        if w is not None and w.is_alive():
            self.cancel.set()
            w.join(timeout=20)
        if self._unlock is not None:
            u, self._unlock = self._unlock, None
            u()

    def publish(self, row: dict[str, Any]) -> None:
        with self.lock:
            self.last = row

    def load_datum(self, ident: str) -> dict[str, Any]:
        return verify_datum_file(self.datum_dir, ident, self.pi_boot)

    def write_status(self, folder: Path, record: dict[str, Any]) -> None:
        with self.status_io:
            save_json(folder / "status.json", record)

    def status(self, ident: str) -> dict[str, Any]:
        path = self.jobs_dir / ident / "status.json"
        with self.status_io:
            if not path.is_file():
                raise FileNotFoundError("Unknown job")
            row = json.loads(path.read_bytes())
        if row["state"] in ("accepted", "running") and row.get("session") != self.session:
            row["state"] = "outcome_unknown_after_restart"
        return row

    def inspect(self) -> dict[str, Any]:
        if not self.io.acquire(False):
            with self.lock:
                if self.active and self.last:
                    return {"source": "running_leg", "job": self.active, "feedback": self.last}
            raise BenchError("Serial operation in progress")
        try:
            with self._open_port() as ser:
                d = TimedDrive(ser, lambda *a, **kw: None, clock=self.clock, station=self.cfg.station)
                _, fp = identity_and_config(d)
                return {"source": "fresh", "identity": fp, "port": self.cfg.serial_device, "feedback": feedback(d)}
        finally:
            self.io.release()

    def submit(self, req: dict[str, Any]) -> dict[str, Any]:
        ident = req.get("id", "")
        if not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{32}", ident):
            raise ValueError("Bad job ID")
        slot = req.get("slot", "")
        is_setup = bool(req.get("is_setup", False))
        if is_setup:
            if not slot.startswith("SETUP_FOR_") or slot[10:] not in self.valid_slots:
                raise ValueError(f"Invalid setup slot {slot!r}")
        elif slot not in self.valid_slots:
            raise ValueError(f"Unknown slot {slot!r}")

        folder = self.jobs_dir / ident
        with self.lock:
            if not self.io.acquire(False):
                raise BenchError("Serial busy")
            try:
                orig = self.load_datum(req["datum"])
                scoped = dict(orig, safe_span_command_units=list(self.cfg.enc_safe_span_ptp))
                folder.mkdir()
                save_json(folder / "request.json", req)
                self.write_status(
                    folder,
                    {
                        "state": "accepted",
                        "session": self.session,
                        "pi_boot": self.pi_boot,
                        "clock_domain": "pi_monotonic_ns_native",
                    },
                )
                self.active, self.last = ident, None
                self.cancel.clear()
                self.worker = threading.Thread(target=self.execute, args=(folder, req, scoped), daemon=False)
                self.worker.start()
            except Exception:
                self.active = None
                self.io.release()
                raise
        return {"id": ident, "state": "accepted"}

    def execute(self, folder: Path, req: dict[str, Any], origin: dict[str, Any]) -> None:
        status: dict[str, Any] = {
            "session": self.session,
            "pi_boot": self.pi_boot,
            "clock_domain": "pi_monotonic_ns_native",
            "state": "running",
            "result": "unknown",
        }
        try:
            self.write_status(folder, status)
            with self._open_port() as ser, (folder / "transactions.jsonl").open("x", encoding="utf-8", buffering=1) as fh:
                def log(event: str, **data: Any) -> None:
                    now = self.clock.monotonic_ns()
                    print(
                        json.dumps(
                            dict(event=event, pi_ns=now, pc_ns=now, clock_domain="pi_monotonic_ns_native", **data),
                            ensure_ascii=False,
                        ),
                        file=fh,
                        flush=True,
                    )

                d = TimedDrive(ser, log, clock=self.clock, station=self.cfg.station)
                d_cfg, fp = identity_and_config(d)
                require_test_config(d_cfg)
                cal = load_matching_calibration(Path(self.cfg.calibration_path), fp)
                if fp != origin["config_sha256"] or d.read(0x1219, 2) < origin["drive_uptime_raw"]:
                    raise BenchError("Drive epoch or config changed")

                rig = GuardedRig(
                    d,
                    origin,
                    cal,
                    self.cancel,
                    log,
                    self.publish,
                    clock=self.clock,
                    tail_target_s=self.cfg.released_rest_target_s,
                )
                rest = RestWindow()
                pre_target = float(req.get("internal_rest_prefix_s", self.cfg.internal_rest_prefix_s))
                deadline = self.clock.monotonic() + max(8.0, pre_target + 5.0)
                while self.clock.monotonic() < deadline:
                    x, _ = rig.guard()
                    if rest.push(d.intervals[ENCODER]["pc_rx_done_ns"], x) >= pre_target:
                        break
                else:
                    raise BenchError("Stationary prefix not measured")

                if req.get("is_special_two_stage"):
                    execute_two_stage_motion(
                        rig,
                        1,
                        mode=req["two_stage_mode"],
                        delta_ptp=int(req["delta_ptp"]),
                        v1_rpm=int(req["v1_rpm"]),
                        v2_rpm=int(req["v2_rpm"]),
                        switch_counts=int(req["switch_counts"]),
                        jog_stop_counts=int(req["jog_stop_counts"]),
                        acc_raw=int(req.get("acc_raw", self.cfg.acc_raw)),
                        dec_raw=int(req.get("dec_raw", self.cfg.dec_raw)),
                        tail_target_s=self.cfg.released_rest_target_s,
                    )
                else:
                    move_single_ptp(
                        rig,
                        1,
                        int(req["delta_ptp"]),
                        int(req["rpm"]),
                        int(req.get("acc_raw", self.cfg.acc_raw)),
                        int(req.get("dec_raw", self.cfg.dec_raw)),
                    )
                final = feedback(d)
                if final["ptp_enable"] or final["jog_enable"] or final["alarm"]:
                    raise BenchError("Release or final state unconfirmed")
                status.update(state="complete", result="released_with_stationary_tail", final=final)
        except Exception as exc:
            status.update(state="failed", error=str(exc))
        finally:
            try:
                self.write_status(folder, status)
            finally:
                with self.lock:
                    self.active = None
                self.io.release()

    def transactions(self, ident: str, offset: int) -> dict[str, Any]:
        path = self.jobs_dir / ident / "transactions.jsonl"
        if not path.exists():
            self.status(ident)
            return {"offset": 0, "rows": []}
        with path.open("rb") as fh:
            if offset < 0 or offset > path.stat().st_size:
                raise ValueError("Invalid offset")
            if offset:
                fh.seek(offset - 1)
                if fh.read(1) != b"\n":
                    raise ValueError("Expected line boundary")
            rows = []
            while len(rows) < 256:
                line = fh.readline()
                if not line.endswith(b"\n"):
                    break
                rows.append(json.loads(line))
                offset = fh.tell()
        return {"offset": offset, "rows": rows}

    def call(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        t1 = self.clock.monotonic_ns()
        try:
            if body is None and path == "feedback":
                res = self.inspect()
            elif body is not None and path == "legs":
                res = self.submit(body)
            elif body is None and path.startswith("legs/") and "/transactions?offset=" in path:
                ident, rest = path[5:].split("/transactions?offset=", 1)
                res = self.transactions(ident, int(rest))
            elif body is not None and path.startswith("legs/") and path.endswith("/stop"):
                ident = path[5:-5]
                with self.lock:
                    if self.active != ident:
                        raise BenchError("No matching active leg")
                    self.cancel.set()
                res = {"stop_requested": True, "id": ident}
            elif body is None and path.startswith("legs/"):
                res = self.status(path[5:])
            else:
                raise FileNotFoundError(f"Unknown resource {path}")
        except (BenchError, OSError) as exc:
            raise RuntimeError(f'409 {{"error": {str(exc)!r}}}') from exc
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            raise RuntimeError(f'400 {{"error": {str(exc)!r}}}') from exc
        t4 = self.clock.monotonic_ns()
        res = dict(res, pi_boot=self.pi_boot, clock_domain="pi_monotonic_ns_native")
        return {"pi_request_ns": t1, "pi_receive_ns": t4, "value": res}


def _resolve_shadow_hook(hook: str | Callable | None) -> Callable | None:
    if hook is None or callable(hook):
        return hook
    if ":" not in hook:
        raise ValueError("--shadow-receipt-hook must be 'module.path:callable_name'")
    mod_name, fn_name = hook.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise ValueError(f"Shadow hook {hook!r} is not callable")
    return fn


def run_leg(
    cohort_dir: Path,
    track: str,
    cfg: SiteConfig,
    datum: str,
    *,
    requested_slot: str | None = None,
    is_setup: bool = False,
    allow_300rpm: bool = False,
    two_stage_mode: str | None = None,
    shadow_receipt_hook: str | Callable | None = None,
    collector_launcher: Callable[[int, int], Any] | None = None,
    servo_factory: Callable[[Path, SiteConfig, set[str]], Ch27ServoClient] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
    boot_id: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute one setup or formal/special leg with strict V2 capture, QC, and retry accounting."""
    cdir = Path(cohort_dir)
    lpath = _ledger_path(cdir, track)
    ledger = json.loads(lpath.read_bytes())
    if ledger.get("datum") != datum:
        raise RuntimeError("Datum mismatch with ledger")
    if ledger.get("site_config_sha256") != cfg.sha256:
        raise RuntimeError("Site config SHA-256 changed since ledger init; re-verify before running")

    target_leg = select_next_leg(ledger, cfg, requested_slot=requested_slot, allow_300rpm=allow_300rpm)
    leg = build_setup_leg(target_leg, cfg) if is_setup else dict(target_leg)
    resolved_two_stage_mode = two_stage_mode or cfg.two_stage_mode
    if leg.get("is_special_two_stage") and not is_setup:
        if resolved_two_stage_mode not in TWO_STAGE_MODES:
            raise RuntimeError(
                f"Special track requires verified two_stage_mode in {TWO_STAGE_MODES} "
                f"(current: {resolved_two_stage_mode!r}); run ch27_probe_two_stage.py first"
            )

    valid_slots = set(ledger["slots"])
    if is_setup:
        att = len(ledger["setup_history"]) + 1
        att_name = f"{leg['slot']}_A{att}"
        out = cdir / "setup_trials" / att_name
        srec = None
    else:
        srec = ledger["slots"][leg["slot"]]
        att = int(srec["next_attempt"])
        att_name = f"{leg['slot']}_A{att}"
        out = cdir / "trials" / att_name
    out.mkdir(parents=True, exist_ok=False)

    client = (
        servo_factory(cdir / "servo_jobs", cfg, valid_slots)
        if servo_factory is not None
        else Ch27ServoClient(cdir / "servo_jobs", cfg, valid_slots, clock=clock, boot_id=boot_id)
    )
    job = uuid.uuid4().hex
    origin = client.load_datum(datum)
    hook_fn = _resolve_shadow_hook(shadow_receipt_hook)

    plan = dict(leg, delta_ptp=None)
    meta: dict[str, Any] = {
        "schema_version": "ch27_attempt_v1",
        "job": job,
        "slot": att_name,
        "track": track,
        "plan": plan,
        "pi_boot": client.pi_boot,
        "site_config_sha256": cfg.sha256,
        "servo_backend": "pi_direct_rs232_ch27",
        "servo_clock_domain": "pi_monotonic_ns_native",
        "engineering_only": bool(is_setup),
        "excluded_from_measured": bool(is_setup),
        "two_stage_mode": resolved_two_stage_mode if leg.get("is_special_two_stage") else None,
        "motion_submitted": False,
        "online_receipts_recorded": False,
        "online_receipt_file": None,
        "online_receipt_status": "NOT_ATTACHED_OFFLINE_ONLY" if hook_fn is None else "PENDING",
    }

    ack = None
    offset = 0
    terminal = False
    last_enc = None
    skipped_setup = False
    raw: Path | None = None
    dispatch_min_s = 5.0 if is_setup else cfg.dispatch_wait_min_s
    dispatch_max_s = 5.8 if is_setup else cfg.dispatch_wait_max_s

    def write(fp: Any, kind: str, item: Any) -> None:
        print(
            json.dumps({"kind": kind, "pi_log_ns": clock.monotonic_ns(), "data": item}, separators=(",", ":")),
            file=fp,
            flush=True,
        )

    try:
        with (out / "servo.jsonl").open("x", encoding="utf-8") as fp, (out / "collector.log").open("x", encoding="utf-8") as log_f:
            write(
                fp,
                "clock_domain",
                {
                    "domain": "pi_monotonic_ns_native",
                    "pi_boot": meta["pi_boot"],
                    "port": cfg.serial_device,
                    "pc_clock_probes_fabricated": False,
                },
            )
            if collector_launcher is not None:
                proc = collector_launcher(leg["seconds"], cfg.plc_poll_hz)
            else:
                if cfg.source_path is None:
                    raise RuntimeError("Site config must come from a file when spawning ch27_capture_v2.py")
                cmd = [
                    sys.executable,
                    "-Bu",
                    str(CAPTURE_V2_SCRIPT),
                    "--site-config",
                    str(cfg.source_path),
                    "--joint",
                    "--seconds",
                    str(leg["seconds"]),
                    "--hz",
                    str(cfg.plc_poll_hz),
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

            with proc:
                try:
                    raw_line = proc.stdout.readline().strip()
                    raw = Path(raw_line)
                    if not raw.is_dir():
                        raise ValueError(f"Capture dir unavailable: {raw_line!r}")
                    meta["joint_archive"] = str(raw)
                    checker = StartAck()
                    while proc.poll() is None:
                        if ack is None:
                            ack = checker.find(raw)
                            if ack:
                                meta["esp_start"] = ack
                                write(fp, "esp_start_ack", ack)
                        if ack and not meta["motion_submitted"] and not skipped_setup:
                            delay = (clock.monotonic_ns() - ack["pi_ack_ns"]) / 1e9
                            if delay > dispatch_max_s:
                                raise RuntimeError(f"Missed dispatch window ({delay:.2f}s > {dispatch_max_s}s); no move issued")
                            if delay >= dispatch_min_s:
                                if last_enc is None:
                                    raise RuntimeError("No servo feedback before dispatch")
                                if leg["requires_fw_074"]:
                                    _verify_esp_074_live(raw, cfg)
                                cur_l, lat5 = read_live_stationary_laser_v2(
                                    raw / "laser.jsonl",
                                    ack["pi_ack_ns"],
                                    clock.monotonic_ns(),
                                    require_v2=cfg.plc_v2_required,
                                )
                                calc = compute_safe_delta(leg, cur_l, last_enc, origin, cfg)
                                if is_setup and not calc["needed"]:
                                    skipped_setup = True
                                    meta["setup_not_needed"] = calc
                                    write(fp, "setup_not_needed", calc)
                                else:
                                    plan["delta_ptp"] = calc["delta_ptp"]
                                    plan["command_direction"] = calc["command_direction"]
                                    meta["dispatch_calc"] = dict(calc, laser_latest5=lat5)
                                    write(fp, "ch27_dispatch_plan", meta["dispatch_calc"])
                                    meta["motion_submitted"] = True
                                    req: dict[str, Any] = {
                                        "id": job,
                                        "datum": datum,
                                        "slot": leg["slot"],
                                        "rpm": leg["speed_setting_rpm"],
                                        "command_direction": calc["command_direction"],
                                        "delta_ptp": calc["delta_ptp"],
                                        "acc_raw": leg.get("acc_raw", cfg.acc_raw),
                                        "dec_raw": leg.get("dec_raw", cfg.dec_raw),
                                        "internal_rest_prefix_s": cfg.internal_rest_prefix_s,
                                        "is_setup": bool(is_setup),
                                        "is_special_two_stage": bool(leg.get("is_special_two_stage") and not is_setup),
                                    }
                                    if req["is_special_two_stage"]:
                                        req.update(
                                            two_stage_mode=resolved_two_stage_mode,
                                            v1_rpm=calc["v1_rpm"],
                                            v2_rpm=calc["v2_rpm"],
                                            switch_counts=calc["switch_counts"],
                                            jog_stop_counts=calc["jog_stop_counts"],
                                        )
                                    write(fp, "move_request", req)
                                    write(fp, "move_ack", client.call("legs", req))

                        if meta["motion_submitted"] and not terminal:
                            res = client.call("legs/" + job)
                            write(fp, "job", res)
                            terminal = res["value"]["state"] in ("failed", "complete", "outcome_unknown_after_restart")
                            if terminal:
                                meta["servo_terminal"] = res["value"]
                        if not meta["motion_submitted"] or terminal:
                            fb = client.call("feedback")
                            write(fp, "feedback", fb)
                            last_enc = fb["value"]["feedback"]["encoder_counts"]
                        else:
                            try:
                                fb = client.call("feedback")
                                write(fp, "feedback", fb)
                                last_enc = fb["value"]["feedback"]["encoder_counts"]
                            except RuntimeError as exc:
                                if "Serial operation in progress" not in str(exc):
                                    raise
                                write(fp, "feedback_pending", str(exc))
                            clock.sleep(0.03)
                    print(proc.stdout.read(), file=log_f)
                    meta["collector_exit"] = proc.wait()
                finally:
                    if meta["motion_submitted"] and not terminal:
                        try:
                            write(fp, "stop_request", client.call("legs/" + job + "/stop", {}))
                        except Exception as exc:
                            meta["stop_ack_error"] = str(exc)

            if meta["motion_submitted"]:
                end_wait = clock.monotonic() + max(30, int(leg["ideal_move_s"]) + 25)
                while not terminal and clock.monotonic() < end_wait:
                    res = client.call("legs/" + job)
                    meta["servo_terminal"] = res["value"]
                    terminal = res["value"]["state"] in ("failed", "complete", "outcome_unknown_after_restart")
                    if not terminal:
                        clock.sleep(0.2)
                while True:
                    page = client.call(f"legs/{job}/transactions?offset={offset}")["value"]
                    if not page["rows"]:
                        break
                    for row in page["rows"]:
                        write(fp, "transaction", row)
                    offset = page["offset"]

            if raw is not None and (raw / "summary.json").exists():
                meta["joint_passed"] = json.loads((raw / "summary.json").read_bytes())["passed"]
            meta["acquired"] = bool(
                ack
                and meta.get("joint_passed")
                and (skipped_setup or (offset and meta.get("servo_terminal", {}).get("state") == "complete"))
            )
    except Exception as exc:
        meta["error"] = repr(exc)
    finally:
        client.close()
        save_json(out / "attempt.json", meta)

    # Skipped setup: extract stationary bias if joint capture passed so L1 gets strict causal prior bias
    if skipped_setup:
        bias_note = None
        if raw is not None and meta.get("joint_passed"):
            try:
                stat_bias = extract_stationary_setup_bias(raw, att_name, meta["pi_boot"])
                save_json(out / "bias_next.json", stat_bias)
                ledger["active_bias_file"] = str(out / "bias_next.json")
                bias_note = "extracted_stationary_bias"
            except Exception as exc:
                bias_note = f"stationary_bias_skipped:{exc}"
        rec = {
            "slot": att_name,
            "dir": str(out),
            "outcome": "already_at_start",
            "calc": meta.get("setup_not_needed"),
            "bias_note": bias_note,
        }
        ledger["setup_history"].append(rec)
        save_json(lpath, ledger)
        return 0, rec

    motion = classify_attempt_motion(out)
    max_attempts = int(ledger.get("max_attempts_per_slot", 1 + cfg.retries_per_slot))

    if not meta.get("acquired"):
        rec = {
            "attempt": att,
            "slot": att_name,
            "dir": str(out),
            "outcome": "failed",
            "closure_category": "acquisition_failure",
            "motion": motion["physical_motion_status"],
            "error": meta.get("error") or motion["failure_code"],
        }
        if is_setup:
            ledger["setup_history"].append(rec)
        else:
            srec["next_attempt"] = att + 1
            srec["retries_used"] = max(0, att - 1)
            srec["attempts"].append(rec)
            if srec["next_attempt"] > max_attempts:
                srec["status"] = "failed"
                srec["closure_category"] = "acquisition_failure"
        if motion["physical_motion_status"] != "confirmed_none":
            ledger["state"] = "paused_after_motion"
            ledger["pause_reason"] = f"{att_name} failed ({motion['physical_motion_status']})"
        save_json(lpath, ledger)
        return 2, rec

    prior = json.loads(Path(ledger["active_bias_file"]).read_bytes()) if ledger.get("active_bias_file") else None
    try:
        info, _after = evaluate_ch27_trial(
            out,
            prior=prior,
            expected_laser_sign=cfg.laser_sign,
            require_plc_v2=cfg.plc_v2_required,
            plan_override=plan,
            require_online_bootstrap=(prior is None),
            write_artifacts=True,
        )
        # Optional same-Pi-boot shadow receipt hook (T1 outer interlock integration)
        if hook_fn is not None and not is_setup:
            receipt_result = hook_fn(out, raw, info, meta["pi_boot"])
            meta["online_receipts_recorded"] = True
            meta["online_receipt_file"] = str(receipt_result.get("receipt_file", out / "online_receipts.jsonl"))
            meta["online_receipt_status"] = str(receipt_result.get("status", "RECORDED"))
            meta["online_receipt_summary"] = receipt_result
            info["online_receipts_recorded"] = True
            info["online_receipt_file"] = meta["online_receipt_file"]
            info["online_receipt_summary"] = receipt_result
            save_json(out / "attempt.json", meta)
            save_json(out / "continuous_qc.json", info)

        rec = {
            "attempt": att,
            "slot": att_name,
            "dir": str(out),
            "outcome": "recorded",
            "closure_category": "recorded",
            "laser_mm": info["laser_mm"],
            "encoder_mm": info["encoder_mm"],
            "delta_ptp": plan["delta_ptp"],
            "prefix_s": info["prefix_s"],
            "tail_s": info["tail_s"],
            "v2_mismatches": info["v2_laser_audit"]["mismatches"],
            "online_receipts_recorded": info["online_receipts_recorded"],
            "excluded_from_measured": bool(is_setup),
        }
        if is_setup:
            ledger["setup_history"].append(rec)
        else:
            srec["next_attempt"] = att + 1
            srec["retries_used"] = max(0, att - 1)
            srec["status"] = "recorded"
            srec["closure_category"] = "recorded"
            srec["completed_dir"] = str(out)
            srec["attempts"].append(rec)
        ledger["active_bias_file"] = str(out / "bias_next.json")
        save_json(lpath, ledger)
        return 0, {"slot": att_name, "status": "recorded", "qc": info}
    except QCError as exc:
        rec = {
            "attempt": att,
            "slot": att_name,
            "dir": str(out),
            "outcome": "qc_failed",
            "closure_category": exc.category,
            "code": exc.code,
            "detail": exc.message,
        }
        if is_setup:
            ledger["setup_history"].append(rec)
        else:
            srec["next_attempt"] = att + 1
            srec["retries_used"] = max(0, att - 1)
            srec["attempts"].append(rec)
            if srec["next_attempt"] > max_attempts:
                srec["status"] = "failed"
                srec["closure_category"] = exc.category
        ledger["state"] = "paused_after_qc"
        ledger["pause_reason"] = f"{att_name} QC failed ({exc.code}): {exc.message}"
        save_json(lpath, ledger)
        return 2, rec


def resume_ledger(cohort_dir: Path, track: str, ack_reason: str) -> dict[str, Any]:
    if not ack_reason.strip():
        raise ValueError("Resume requires a non-empty operator acknowledgment reason")
    lpath = _ledger_path(cohort_dir, track)
    ledger = json.loads(lpath.read_bytes())
    prev_state = ledger["state"]
    ledger["resume_history"].append(
        {
            "utc": datetime.now(timezone.utc).isoformat(),
            "from_state": prev_state,
            "prev_pause_reason": ledger.get("pause_reason"),
            "ack_reason": ack_reason.strip(),
        }
    )
    ledger["state"] = "ready"
    ledger["pause_reason"] = None
    save_json(lpath, ledger)
    return ledger


def qc_summary(cohort_dir: Path, track: str) -> dict[str, Any]:
    """Generate cohort-level QC & denominator accounting summary."""
    lpath = _ledger_path(cohort_dir, track)
    ledger = json.loads(lpath.read_bytes())
    slots = ledger["slots"]
    order = ledger["order"]
    counts = {"recorded": 0, "failed": 0, "not_run": 0}
    categories: dict[str, int] = {}
    total_attempts = 0
    retries_used = 0
    v2_mismatches_total = 0
    online_receipt_count = 0
    prefixes: list[float] = []
    tails: list[float] = []
    missing_ids: list[str] = []

    for slot in order:
        srec = slots[slot]
        st = srec["status"]
        counts[st] = counts.get(st, 0) + 1
        cat = srec.get("closure_category") or st
        categories[cat] = categories.get(cat, 0) + 1
        total_attempts += len(srec["attempts"])
        retries_used += int(srec.get("retries_used", 0))
        if st != "recorded":
            missing_ids.append(slot)
        for a in srec["attempts"]:
            if a.get("outcome") == "recorded":
                if a.get("prefix_s") is not None:
                    prefixes.append(float(a["prefix_s"]))
                if a.get("tail_s") is not None:
                    tails.append(float(a["tail_s"]))
                v2_mismatches_total += int(a.get("v2_mismatches", 0))
                if a.get("online_receipts_recorded"):
                    online_receipt_count += 1

    return {
        "schema_version": "ch27_qc_summary_v1",
        "track": track,
        "state": ledger["state"],
        "pause_reason": ledger.get("pause_reason"),
        "planned_slots": len(order),
        "status_counts": counts,
        "closure_categories": categories,
        "missing_or_failed_slots": missing_ids,
        "total_attempts_preserved": total_attempts,
        "total_retries_used": retries_used,
        "v2_laser_mismatches_total": v2_mismatches_total,
        "min_prefix_s": round(min(prefixes), 4) if prefixes else None,
        "min_tail_s": round(min(tails), 4) if tails else None,
        "recorded_with_online_receipts": online_receipt_count,
        "setup_events": len(ledger.get("setup_history", [])),
    }


def main() -> int:
    os.umask(0o077)
    ap = argparse.ArgumentParser(description="Ch27 unified ledger & scheduler (formal 36 + special 6)")
    ap.add_argument("--cohort-dir", type=Path, required=True)
    ap.add_argument("--track", choices=("formal", "special"), required=True)
    ap.add_argument("--site-config", type=Path, required=True)
    ap.add_argument("--allow-unverified-config", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    si = sub.add_parser("init")
    si.add_argument("--design-csv", type=Path)
    si.add_argument("--datum", required=True)
    si.add_argument("--prior-bias", type=Path)

    sub.add_parser("status")
    sub.add_parser("qc-summary")

    sres = sub.add_parser("resume")
    sres.add_argument("--ack-reason", required=True)

    ss = sub.add_parser("run-setup")
    ss.add_argument("--datum", required=True)
    ss.add_argument("--slot")
    ss.add_argument("--allow-300rpm", action="store_true")

    sr = sub.add_parser("run-one")
    sr.add_argument("--datum", required=True)
    sr.add_argument("--slot")
    sr.add_argument("--allow-300rpm", action="store_true")
    sr.add_argument("--two-stage-mode", choices=TWO_STAGE_MODES)
    sr.add_argument("--shadow-receipt-hook", help="Optional module:callable for same-Pi-boot T1 receipts")

    args = ap.parse_args()
    req_verified = (not args.allow_unverified_config) and args.cmd in ("run-setup", "run-one")
    cfg = load_site_config(args.site_config, require_verified_install=req_verified)

    if args.cmd == "init":
        default_csv = HERE / ("ch27_formal_36legs.csv" if args.track == "formal" else "ch27_special_6legs.csv")
        led = init_ledger(args.cohort_dir, args.track, cfg, args.design_csv or default_csv, args.datum, prior_bias=args.prior_bias)
        print(json.dumps({"state": led["state"], "track": led["track"], "slots": len(led["order"]), "first": led["order"][:2]}, indent=2))
        return 0
    if args.cmd == "status":
        print(_ledger_path(args.cohort_dir, args.track).read_text(encoding="utf-8"))
        return 0
    if args.cmd == "qc-summary":
        print(json.dumps(qc_summary(args.cohort_dir, args.track), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "resume":
        led = resume_ledger(args.cohort_dir, args.track, args.ack_reason)
        print(json.dumps({"state": led["state"], "resume_count": len(led["resume_history"])}, indent=2))
        return 0
    if args.cmd == "run-setup":
        rc, rec = run_leg(
            args.cohort_dir,
            args.track,
            cfg,
            args.datum,
            requested_slot=args.slot,
            is_setup=True,
            allow_300rpm=args.allow_300rpm,
        )
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return rc
    if args.cmd == "run-one":
        rc, rec = run_leg(
            args.cohort_dir,
            args.track,
            cfg,
            args.datum,
            requested_slot=args.slot,
            is_setup=False,
            allow_300rpm=args.allow_300rpm,
            two_stage_mode=args.two_stage_mode,
            shadow_receipt_hook=args.shadow_receipt_hook,
        )
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return rc
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
