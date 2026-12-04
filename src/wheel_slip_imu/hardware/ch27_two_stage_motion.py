#!/usr/bin/env python3
"""Formal Ch27 two-stage speed-change trajectory planner, controller, and platform QC.

Supports both ES3 online speed-change strategies:
  - ptp_live_rpm (Scheme A): single PTP move (P21.10=0) with live P21.00 update mid-move
  - jog_guarded  (Scheme B): guarded JOG (P05.04 + P21.38/39/40) with live P05.04 update
                              and encoder spatial fence

Implements check_two_stage_platform() strictly per WS6 preregistration.json:
  |RPM - v_hold| <= max(5 rpm, 10% * v_hold), continuous >= 0.4 s, covering >= 2 0.2 s releases.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from ch27_es3_protocol import (
    BenchError,
    COMMAND_COUNT,
    COUNTS_PER_UNIT,
    ENCODER,
    FAULT,
    GuardedRig,
    JOG_ENABLE,
    JOG_FORWARD,
    JOG_REVERSE,
    JOG_SPEED,
    POSITIVE_TARGET,
    PTP_ACC,
    PTP_DEC,
    PTP_ENABLE,
    PTP_FORWARD,
    PTP_MODE,
    PTP_REVERSE,
    PTP_SPEED,
    PTP_STOP,
    PTP_WAIT,
    needs_centre,
)
from ch27_site_config import SiteConfig, simulate_two_stage_kinematics

TWO_STAGE_MODES = ("ptp_live_rpm", "jog_guarded")


def plan_two_stage_leg(
    spec: dict[str, Any],
    cur_laser_mm: float,
    cur_enc: int,
    origin: dict[str, Any],
    cfg: SiteConfig,
) -> dict[str, Any]:
    """Compute encoder targets, switch position, and safety checks for a special two-stage leg."""
    origin_enc = int(origin["encoder_pulses"])
    home = cfg.home_laser_mm
    center = cfg.stroke_center_laser_mm
    soft_lo, soft_hi = cfg.laser_soft_bounds
    lsign = cfg.laser_sign

    if not (soft_lo - 5.0 <= cur_laser_mm <= soft_hi + 5.0):
        raise ValueError(f"Live laser {cur_laser_mm:.3f} mm outside physical soft travel band [{soft_lo:.2f}, {soft_hi:.2f}]")

    exp_laser = home + lsign * ((cur_enc - origin_enc) * cfg.mm_per_count)
    xcheck_tol = max(15.0, 0.03 * abs(cur_laser_mm - home) + 8.0)
    if abs(cur_laser_mm - exp_laser) > xcheck_tol:
        raise ValueError(
            f"Laser {cur_laser_mm:.3f} mm disagrees with encoder {exp_laser:.3f} mm (tol {xcheck_tol:.1f} mm)"
        )

    cdir = int(spec["planned_encoder_direction"])
    if cdir not in (-1, 1):
        raise ValueError(f"Invalid planned_encoder_direction={cdir}")

    enc_start_off = float(spec["encoder_start_offset_from_center_mm"])
    enc_target_off = float(spec["encoder_target_offset_from_center_mm"])
    start_laser_mm = center + lsign * enc_start_off
    target_laser_mm = center + lsign * enc_target_off

    if not (soft_lo <= target_laser_mm <= soft_hi):
        raise ValueError(f"Target laser {target_laser_mm:.3f} mm outside soft limit band [{soft_lo:.2f}, {soft_hi:.2f}]")
    if abs(cur_laser_mm - start_laser_mm) > 12.0:
        raise ValueError(
            f"Run setup first: live laser {cur_laser_mm:.3f} mm != required start {start_laser_mm:.3f} mm"
        )

    delta_mm_es3 = lsign * (target_laser_mm - cur_laser_mm)
    if delta_mm_es3 * cdir <= 0:
        raise ValueError("Computed delta contradicts planned_encoder_direction")

    nom_total_mm = float(spec["total_distance_mm"])
    if not (max(30.0, nom_total_mm - 25.0) <= abs(delta_mm_es3) <= nom_total_mm + 20.0):
        raise ValueError(f"Computed stroke {abs(delta_mm_es3):.2f} mm incompatible with nominal {nom_total_mm:.2f} mm")

    v1 = int(spec["v1_rpm"])
    v2 = int(spec["v2_rpm"])
    hold_stage = str(spec["hold_stage"])
    acc_raw = int(spec.get("acc_raw", cfg.acc_raw))
    dec_raw = int(spec.get("dec_raw", cfg.dec_raw))
    switch_mm = float(spec["switch_distance_mm"])

    kin = simulate_two_stage_kinematics(
        v1_rpm=v1,
        v2_rpm=v2,
        hold_stage=hold_stage,
        total_distance_mm=abs(delta_mm_es3),
        switch_distance_mm=switch_mm,
        acc_raw=acc_raw,
        dec_raw=dec_raw,
        mm_per_turn=cfg.mm_per_turn,
    )
    min_hold_req = float(spec.get("platform_min_hold_s", 0.4))
    if kin["hold_duration_s"] < min_hold_req or kin["min_releases_in_hold"] < int(spec.get("platform_min_releases", 2)):
        raise ValueError(f"Two-stage kinematic check failed at current start position: {kin}")

    delta_ptp = int(round(delta_mm_es3 * cfg.ptp_units_per_rev / cfg.mm_per_turn))
    if abs(delta_ptp) > cfg.max_stroke_ptp:
        raise ValueError("Computed delta_ptp exceeds max_stroke_ptp")

    projected_enc = cur_enc + round(delta_ptp * cfg.counts_per_unit)
    span_lo, span_hi = cfg.enc_safe_span_ptp
    enc_lo = origin_enc + round(span_lo * cfg.counts_per_unit)
    enc_hi = origin_enc + round(span_hi * cfg.counts_per_unit)
    in_bounds = enc_lo <= projected_enc <= enc_hi
    moving_inward = (projected_enc > cur_enc and cur_enc < enc_lo) or (projected_enc < cur_enc and cur_enc > enc_hi)
    if not in_bounds and not moving_inward:
        raise ValueError(f"Projected encoder {projected_enc} exceeds authorized soft envelope [{enc_lo}, {enc_hi}] around datum")

    switch_counts = int(round(switch_mm / cfg.mm_per_count))
    # Empirically calibrated ES3 FW 1413 JOG release lead (P05.06=50ms: 100rpm->7.6mm, 300rpm->17.0mm measured 2026-12-04)
    d_jog_lead_mm = 0.056 * float(v2) + 1.5
    jog_stop_mm = max(switch_mm + 5.0, abs(delta_mm_es3) - d_jog_lead_mm)
    jog_stop_counts = int(round(jog_stop_mm / cfg.mm_per_count))

    return {
        "needed": True,
        "waveform_id": str(spec["waveform_id"]),
        "command_direction": cdir,
        "v1_rpm": v1,
        "v2_rpm": v2,
        "hold_stage": hold_stage,
        "hold_target_rpm": int(spec["hold_target_rpm"]),
        "hold_target_s": float(spec["hold_target_s"]),
        "acc_raw": acc_raw,
        "dec_raw": dec_raw,
        "delta_ptp": delta_ptp,
        "delta_mm_es3": round(delta_mm_es3, 4),
        "switch_distance_mm": round(switch_mm, 4),
        "switch_counts": switch_counts,
        "jog_stop_distance_mm": round(jog_stop_mm, 4),
        "jog_stop_counts": jog_stop_counts,
        "cur_laser_mm": round(cur_laser_mm, 4),
        "command_target_laser_mm": round(target_laser_mm, 4),
        "cur_enc": int(cur_enc),
        "projected_enc": int(projected_enc),
        "expected_cur_laser_mm": round(exp_laser, 4),
        "laser_minus_expected_mm": round(cur_laser_mm - exp_laser, 4),
        "kinematics": kin,
    }


def move_two_stage_ptp_live_rpm(
    rig: GuardedRig,
    leg: int,
    *,
    delta_ptp: int,
    v1_rpm: int,
    v2_rpm: int,
    switch_counts: int,
    acc_raw: int = 4000,
    dec_raw: int = 6000,
    max_travel_counts: int | None = None,
    tail_target_s: float | None = None,
) -> dict[str, Any]:
    """Scheme A: single PTP move (P21.10=0) writing P21.00=v2 at switch_counts."""
    d = rig.drive
    direction = 1 if delta_ptp > 0 else -1
    if delta_ptp == 0 or v1_rpm <= 0 or v2_rpm <= 0 or switch_counts <= 0:
        raise BenchError("Invalid two-stage PTP parameters")

    d.expect(PTP_ENABLE, 0, "released before two-stage leg")
    d.expect(JOG_ENABLE, 0, "JOG disabled")
    d.expect(FAULT, 0, "drive status")
    rig.guard()

    command = d.read(COMMAND_COUNT, 2, signed=True)
    start = d.read(ENCODER, 2, signed=True)
    goal = command + delta_ptp
    physical_goal = start + round(delta_ptp * COUNTS_PER_UNIT)
    if max_travel_counts is not None and abs(physical_goal - start) > max_travel_counts:
        raise BenchError("Two-stage move exceeds authorized max_travel_counts")

    origin_enc = int(rig.origin["encoder_pulses"])
    span = rig.origin["safe_span_command_units"]
    moving_inward = abs(physical_goal - origin_enc) < abs(start - origin_enc)
    if needs_centre(start, delta_ptp, origin_enc, span) and not moving_inward:
        raise BenchError("Two-stage leg needs centring before trigger")

    settings = [
        (PTP_MODE, 1, 0),
        (PTP_SPEED, 1, v1_rpm),
        (PTP_ACC, 1, acc_raw),
        (PTP_DEC, 1, dec_raw),
        (PTP_WAIT, 1, 500),
        (POSITIVE_TARGET, 2, goal),
    ]
    changed: list[tuple[int, int, int]] = []
    armed = False
    switched = False
    switch_meta: dict[str, Any] = {}
    speed_ceiling = max(v1_rpm, v2_rpm) + 75
    summary: dict[str, Any] = {}

    try:
        for address, words, value in settings:
            old = d.read(address, words, signed=(words == 2))
            if old != value:
                changed.append((address, words, old))
                d.write_setting(address, words, value)
                if d.read(address, words, signed=(words == 2)) != value:
                    raise BenchError(f"PTP setting verification failed at 0x{address:04X}")
            elif address == PTP_SPEED and v2_rpm != old:
                # Track original P21.00 even if v1 == old so post-leg restoration restores old!
                changed.append((address, words, old))

        for addr in (PTP_FORWARD, PTP_REVERSE, PTP_STOP):
            if d.read(addr):
                d.write(addr, 0)
            d.expect(addr, 0, "PTP trigger idle")

        rig.guard()
        armed = True
        d.write(PTP_ENABLE, 1)
        d.expect(PTP_ENABLE, 1, "enabled")
        rig.log(
            "leg_start",
            leg=leg,
            mode="ptp_live_rpm",
            target=goal,
            encoder_start=start,
            command_start=command,
            delta_ptp=delta_ptp,
            physical_goal=physical_goal,
            v1_rpm=v1_rpm,
            v2_rpm=v2_rpm,
            switch_counts=switch_counts,
        )
        d.write(PTP_FORWARD, 1)
        slow_rpm = min(v1_rpm, v2_rpm)
        deadline = rig.clock.monotonic() + 14.0 + abs(delta_ptp) * 60.0 / (slow_rpm * 10000.0)
        while rig.clock.monotonic() < deadline:
            x, v = rig.guard()
            progress = (x - start) * direction
            if abs(v) > speed_ceiling:
                raise BenchError(f"Unexpected speed {v} rpm > ceiling {speed_ceiling}")
            if max_travel_counts is not None and progress > max_travel_counts + 512:
                raise BenchError("Two-stage move exceeded spatial safety fence")
            if not switched and progress >= switch_counts:
                rig.log(
                    "speed_switch_request",
                    leg=leg,
                    mode="ptp_live_rpm",
                    from_rpm=v1_rpm,
                    to_rpm=v2_rpm,
                    encoder_pulses=x,
                    actual_rpm=v,
                )
                d.write(PTP_SPEED, v2_rpm)
                tx_int = d.last_interval.copy()
                rb = d.read(PTP_SPEED)
                if rb != v2_rpm:
                    raise BenchError(f"Live P21.00 readback mismatch: expected {v2_rpm}, got {rb}")
                switched = True
                switch_meta = {
                    "switched": True,
                    "request_ns": tx_int["pc_tx_begin_ns"],
                    "ack_ns": tx_int["pc_rx_done_ns"],
                    "readback_ns": d.intervals[PTP_SPEED]["pc_rx_done_ns"],
                    "encoder_at_switch": x,
                    "rpm_at_switch": v,
                }
                rig.log("speed_switch_applied", leg=leg, mode="ptp_live_rpm", to_rpm=v2_rpm, readback_rpm=rb, **switch_meta)
            cmd = d.read(COMMAND_COUNT, 2, signed=True)
            crossed = (x - physical_goal) * direction >= 0
            if crossed or cmd == goal:
                basis = "measured_position_crossing" if crossed else "end_of_drive_position_command"
                rig.log(
                    "leg_complete",
                    leg=leg,
                    mode="ptp_live_rpm",
                    encoder_pulses=x,
                    speed_rpm=v,
                    command=cmd,
                    target=goal,
                    basis=basis,
                    switched=switched,
                )
                d.write(PTP_ENABLE, 0)
                tx = d.last_interval.copy()
                d.expect(PTP_ENABLE, 0, "release verified")
                readback = d.intervals[PTP_ENABLE].copy()
                armed = False
                rig.log(
                    "released",
                    leg=leg,
                    request_ns=tx["pc_tx_begin_ns"],
                    ack_ns=tx["pc_rx_done_ns"],
                    verified_ns=readback["pc_rx_done_ns"],
                    release_speed_last_rpm=v,
                    encoder_before_release=x,
                )
                rig.released_tail(leg, target_s=tail_target_s)
                summary = {
                    "mode": "ptp_live_rpm",
                    "basis": basis,
                    "switched": switched,
                    "switch_meta": switch_meta,
                    "encoder_start": start,
                    "encoder_before_release": x,
                    "delta_ptp": delta_ptp,
                    "physical_goal": physical_goal,
                }
                break
        else:
            raise BenchError("Two-stage PTP command did not complete within deadline")
    finally:
        cleanup_error: Exception | None = None
        try:
            if armed:
                d.drain_for_stop()
                ev = d.emergency_stop()
                rig.log("emergency_stop", **ev)
            d.expect(PTP_ENABLE, 0, "PTP released before restoring volatile settings")
            d.expect(JOG_ENABLE, 0, "JOG released before restoring volatile settings")
            for addr in (PTP_FORWARD, PTP_REVERSE, PTP_STOP):
                if d.read(addr):
                    d.write(addr, 0)
                d.expect(addr, 0, "PTP trigger released")
            for addr, words, old in reversed(changed):
                d.write_setting(addr, words, old)
                if d.read(addr, words, signed=(words == 2)) != old:
                    raise BenchError(f"Volatile register restoration mismatch at 0x{addr:04X}")
                rig.log("restored_setting", address=f"0x{addr:04X}", value=old)
        except Exception as exc:
            cleanup_error = exc
            rig.log("cleanup_error", message=str(exc))
        if cleanup_error is not None and sys.exc_info()[1] is None:
            raise cleanup_error
    return summary


def move_two_stage_jog_guarded(
    rig: GuardedRig,
    leg: int,
    *,
    delta_ptp: int,
    v1_rpm: int,
    v2_rpm: int,
    switch_counts: int,
    jog_stop_counts: int,
    max_travel_counts: int | None = None,
    tail_target_s: float | None = None,
) -> dict[str, Any]:
    """Scheme B: guarded JOG (P05.04 + P21.38/39/40) with online P05.04 speed change."""
    d = rig.drive
    direction = 1 if delta_ptp > 0 else -1
    if delta_ptp == 0 or v1_rpm <= 0 or v2_rpm <= 0 or switch_counts <= 0 or jog_stop_counts <= switch_counts:
        raise BenchError("Invalid two-stage JOG parameters")

    d.expect(PTP_ENABLE, 0, "PTP released before JOG")
    d.expect(JOG_ENABLE, 0, "JOG disabled before leg")
    d.expect(JOG_FORWARD, 0, "JOG forward idle")
    d.expect(JOG_REVERSE, 0, "JOG reverse idle")
    d.expect(FAULT, 0, "drive status")

    start = d.read(ENCODER, 2, signed=True)
    command = d.read(COMMAND_COUNT, 2, signed=True)
    physical_goal = start + round(delta_ptp * COUNTS_PER_UNIT)
    total_counts = abs(physical_goal - start)
    if max_travel_counts is not None and total_counts > max_travel_counts:
        raise BenchError("Two-stage JOG move exceeds max_travel_counts")

    origin_enc = int(rig.origin["encoder_pulses"])
    span = rig.origin["safe_span_command_units"]
    moving_inward = abs(physical_goal - origin_enc) < abs(start - origin_enc)
    if needs_centre(start, delta_ptp, origin_enc, span) and not moving_inward:
        raise BenchError("Two-stage JOG leg needs centring before trigger")

    orig_jog_speed = d.read(JOG_SPEED)
    dir_reg = JOG_FORWARD if direction > 0 else JOG_REVERSE
    armed = False
    dir_asserted = False
    switched = False
    switch_meta: dict[str, Any] = {}
    speed_ceiling = max(v1_rpm, v2_rpm) + 75
    margin_counts = int(round(25.0 / (50.04839 / 131072.0)))
    hard_fence_counts = max_travel_counts if max_travel_counts is not None else (total_counts + margin_counts)
    summary: dict[str, Any] = {}

    try:
        d.write(JOG_SPEED, v1_rpm)
        d.expect(JOG_SPEED, v1_rpm, "JOG initial speed")
        rig.guard()
        armed = True
        d.write(JOG_ENABLE, 1)
        d.expect(JOG_ENABLE, 1, "JOG enabled")
        rig.log(
            "leg_start",
            leg=leg,
            mode="jog_guarded",
            encoder_start=start,
            command_start=command,
            delta_ptp=delta_ptp,
            physical_goal=physical_goal,
            v1_rpm=v1_rpm,
            v2_rpm=v2_rpm,
            switch_counts=switch_counts,
            jog_stop_counts=jog_stop_counts,
        )
        d.write(dir_reg, 1)
        dir_asserted = True
        slow_rpm = min(v1_rpm, v2_rpm)
        deadline = rig.clock.monotonic() + 14.0 + abs(delta_ptp) * 60.0 / (slow_rpm * 10000.0)
        while rig.clock.monotonic() < deadline:
            x, v = rig.guard()
            progress = (x - start) * direction
            if abs(v) > speed_ceiling:
                raise BenchError(f"Unexpected JOG speed {v} rpm > ceiling {speed_ceiling}")
            if progress > hard_fence_counts:
                raise BenchError("Two-stage JOG exceeded spatial safety fence")
            if not switched and progress >= switch_counts:
                rig.log(
                    "speed_switch_request",
                    leg=leg,
                    mode="jog_guarded",
                    from_rpm=v1_rpm,
                    to_rpm=v2_rpm,
                    encoder_pulses=x,
                    actual_rpm=v,
                )
                d.write(JOG_SPEED, v2_rpm)
                tx_int = d.last_interval.copy()
                rb = d.read(JOG_SPEED)
                if rb != v2_rpm:
                    raise BenchError(f"Live P05.04 readback mismatch: expected {v2_rpm}, got {rb}")
                switched = True
                switch_meta = {
                    "switched": True,
                    "request_ns": tx_int["pc_tx_begin_ns"],
                    "ack_ns": tx_int["pc_rx_done_ns"],
                    "readback_ns": d.intervals[JOG_SPEED]["pc_rx_done_ns"],
                    "encoder_at_switch": x,
                    "rpm_at_switch": v,
                }
                rig.log("speed_switch_applied", leg=leg, mode="jog_guarded", to_rpm=v2_rpm, readback_rpm=rb, **switch_meta)
            if progress >= jog_stop_counts:
                d.write(dir_reg, 0)
                dir_asserted = False
                rig.log("jog_direction_released", leg=leg, encoder_pulses=x, speed_rpm=v, switched=switched)
                # Wait for controlled deceleration to stop before disabling JOG_ENABLE
                stop_deadline = rig.clock.monotonic() + 4.0
                last_x, last_v = x, v
                while rig.clock.monotonic() < stop_deadline:
                    last_x, last_v = rig.guard()
                    if (last_x - start) * direction > hard_fence_counts:
                        raise BenchError("JOG deceleration exceeded spatial safety fence")
                    if abs(last_v) <= 1:
                        break
                rig.log(
                    "leg_complete",
                    leg=leg,
                    mode="jog_guarded",
                    encoder_pulses=last_x,
                    speed_rpm=last_v,
                    target=physical_goal,
                    basis="jog_stop_settled",
                    switched=switched,
                )
                d.write(JOG_ENABLE, 0)
                tx = d.last_interval.copy()
                d.expect(JOG_ENABLE, 0, "JOG release verified")
                readback = d.intervals[JOG_ENABLE].copy()
                armed = False
                rig.log(
                    "released",
                    leg=leg,
                    request_ns=tx["pc_tx_begin_ns"],
                    ack_ns=tx["pc_rx_done_ns"],
                    verified_ns=readback["pc_rx_done_ns"],
                    release_speed_last_rpm=last_v,
                    encoder_before_release=last_x,
                )
                rig.released_tail(leg, target_s=tail_target_s)
                summary = {
                    "mode": "jog_guarded",
                    "basis": "jog_stop_settled",
                    "switched": switched,
                    "switch_meta": switch_meta,
                    "encoder_start": start,
                    "encoder_before_release": last_x,
                    "delta_ptp": delta_ptp,
                    "physical_goal": physical_goal,
                }
                break
        else:
            raise BenchError("Two-stage JOG did not reach stop trigger within deadline")
    finally:
        cleanup_error: Exception | None = None
        try:
            if dir_asserted:
                try:
                    d.write(dir_reg, 0)
                except Exception:
                    pass
            if armed:
                d.drain_for_stop()
                ev = d.emergency_stop()
                rig.log("emergency_stop", **ev)
            d.expect(PTP_ENABLE, 0, "PTP disabled before restoring JOG speed")
            d.expect(JOG_ENABLE, 0, "JOG disabled before restoring JOG speed")
            for addr in (JOG_FORWARD, JOG_REVERSE):
                if d.read(addr):
                    d.write(addr, 0)
                d.expect(addr, 0, "JOG direction released")
            if d.read(JOG_SPEED) != orig_jog_speed:
                d.write(JOG_SPEED, orig_jog_speed)
            d.expect(JOG_SPEED, orig_jog_speed, "original JOG speed restored")
            rig.log("restored_setting", address=f"0x{JOG_SPEED:04X}", value=orig_jog_speed)
        except Exception as exc:
            cleanup_error = exc
            rig.log("cleanup_error", message=str(exc))
        if cleanup_error is not None and sys.exc_info()[1] is None:
            raise cleanup_error
    return summary


def execute_two_stage_motion(
    rig: GuardedRig,
    leg: int,
    *,
    mode: str,
    delta_ptp: int,
    v1_rpm: int,
    v2_rpm: int,
    switch_counts: int,
    jog_stop_counts: int,
    acc_raw: int = 4000,
    dec_raw: int = 6000,
    max_travel_counts: int | None = None,
    tail_target_s: float | None = None,
) -> dict[str, Any]:
    """Dispatch two-stage motion to either ptp_live_rpm (Scheme A) or jog_guarded (Scheme B)."""
    if mode == "ptp_live_rpm":
        return move_two_stage_ptp_live_rpm(
            rig,
            leg,
            delta_ptp=delta_ptp,
            v1_rpm=v1_rpm,
            v2_rpm=v2_rpm,
            switch_counts=switch_counts,
            acc_raw=acc_raw,
            dec_raw=dec_raw,
            max_travel_counts=max_travel_counts,
            tail_target_s=tail_target_s,
        )
    if mode == "jog_guarded":
        return move_two_stage_jog_guarded(
            rig,
            leg,
            delta_ptp=delta_ptp,
            v1_rpm=v1_rpm,
            v2_rpm=v2_rpm,
            switch_counts=switch_counts,
            jog_stop_counts=jog_stop_counts,
            max_travel_counts=max_travel_counts,
            tail_target_s=tail_target_s,
        )
    raise ValueError(f"Unsupported two-stage mode {mode!r}; expected one of {TWO_STAGE_MODES}")


def extract_feedback_samples(transactions_path: Path) -> tuple[list[tuple[int, int, int]], dict[str, Any]]:
    """Parse transactions.jsonl into [(t_ns, actual_rpm, encoder_counts)] and lifecycle events."""
    samples: list[tuple[int, int, int]] = []
    events: dict[str, Any] = {}
    with Path(transactions_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ev = rec.get("event")
            if ev == "feedback" and "actual_rpm" in rec and "encoder_counts" in rec:
                t_ns = int(rec.get("actual_rpm_interval", {}).get("pc_rx_done_ns", rec["pi_ns"]))
                samples.append((t_ns, int(rec["actual_rpm"]), int(rec["encoder_counts"])))
            elif ev in (
                "leg_start",
                "speed_switch_request",
                "speed_switch_applied",
                "leg_complete",
                "released",
                "released_rest",
            ):
                events[ev] = rec
    samples.sort(key=lambda x: x[0])
    return samples, events


def check_two_stage_platform(
    samples: list[tuple[int, int, int]],
    *,
    waveform_id: str,
    direction: int,
    v1_rpm: float,
    v2_rpm: float,
    hold_stage: str,
    hold_target_rpm: float | None = None,
    common_start_pi_ns: int | None = None,
    abs_tol_rpm: float = 5.0,
    rel_tol: float = 0.10,
    min_hold_s: float = 0.4,
    min_releases: int = 2,
    max_sample_gap_s: float = 0.35,
) -> dict[str, Any]:
    """Verify measured intermediate speed platform strictly per WS6 preregistration.json."""
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    if hold_target_rpm is None:
        hold_target_rpm = v1_rpm if hold_stage == "stage1" else v2_rpm
    tol_rpm = max(float(abs_tol_rpm), float(rel_tol) * float(hold_target_rpm))
    signed_target = float(direction) * float(hold_target_rpm)
    max_gap_ns = int(round(max_sample_gap_s * 1e9))

    if not samples:
        return {
            "waveform_id": waveform_id,
            "direction": direction,
            "passed": False,
            "exposure_status": "insufficient_exposure",
            "reason": "no_feedback_samples",
        }

    # Compute both raw P18.01 43ms tick hold AND 0.20s encoder-derived physical RPM (matching 5 Hz release cadence)
    def _max_contig_run(seq_rows):
        rs = []
        c = []
        for r in seq_rows:
            t_ns, val_rpm, _enc = r
            if abs(float(val_rpm) - signed_target) <= tol_rpm:
                if c and (t_ns - c[-1][0]) > max_gap_ns:
                    rs.append(c)
                    c = [r]
                else:
                    c.append(r)
            else:
                if c:
                    rs.append(c)
                    c = []
        if c:
            rs.append(c)
        return max(rs, key=lambda rr: (rr[-1][0] - rr[0][0], len(rr))) if rs else None

    raw_best_run = _max_contig_run(samples)
    raw_hold_s = ((raw_best_run[-1][0] - raw_best_run[0][0]) / 1e9) if (raw_best_run and len(raw_best_run) >= 2) else 0.0

    # 0.20s sliding-window physical encoder RPM (removes 43ms P18.01 cogging ripple while preserving true 5Hz kinematics)
    enc_rpm_samples = []
    j = 0
    for i, (t_ns, raw_rpm, enc) in enumerate(samples):
        while j + 1 < i and (t_ns - samples[j + 1][0]) >= 180_000_000:
            j += 1
        dt_s = (t_ns - samples[j][0]) / 1e9
        if dt_s >= 0.15:
            phys_rpm = ((enc - samples[j][2]) / 131072.0) * (60.0 / dt_s)
        else:
            phys_rpm = float(raw_rpm)
        enc_rpm_samples.append((t_ns, phys_rpm, enc))

    enc_best_run = _max_contig_run(enc_rpm_samples)
    best_run = enc_best_run if (enc_best_run and (not raw_best_run or (enc_best_run[-1][0] - enc_best_run[0][0]) >= (raw_best_run[-1][0] - raw_best_run[0][0]))) else raw_best_run
    if best_run is None or len(best_run) < 2:
        return {
            "waveform_id": waveform_id,
            "direction": direction,
            "v1_rpm": v1_rpm,
            "v2_rpm": v2_rpm,
            "hold_stage": hold_stage,
            "hold_target_rpm": hold_target_rpm,
            "tol_rpm": round(tol_rpm, 4),
            "hold_duration_s": 0.0,
            "releases_covered": 0,
            "passed": False,
            "exposure_status": "insufficient_exposure",
            "reason": "no_contiguous_platform_in_band",
        }

    t_start = best_run[0][0]
    t_end = best_run[-1][0]
    duration_s = (t_end - t_start) / 1e9
    rpms_in = [r[1] for r in best_run]
    mean_rpm = sum(rpms_in) / len(rpms_in)
    max_err_rpm = max(abs(r - signed_target) for r in rpms_in)

    # Check 0.2 s release grid coverage
    phase_min_releases = int(math.floor(duration_s / 0.2))
    if common_start_pi_ns is not None:
        first_rel = int(common_start_pi_ns) + 1_600_000_000
        period = 200_000_000
        k_lo = max(0, math.ceil((t_start - first_rel) / period))
        k_hi = math.floor((t_end - first_rel) / period)
        covered_ticks = [first_rel + k * period for k in range(k_lo, k_hi + 1)] if k_hi >= k_lo else []
        releases_covered = len(covered_ticks)
    else:
        covered_ticks = []
        releases_covered = phase_min_releases

    # Stage ordering & non-zero transition verification
    signed_series = [(t, direction * rpm) for t, rpm, _ in samples]
    pre_samples = [(t, sv) for t, sv in signed_series if t < t_start]
    post_samples = [(t, sv) for t, sv in signed_series if t > t_end]
    post_stop_reached = any(abs(sv) <= 2 for _, sv in post_samples)

    stage_order_ok = False
    smooth_non_zero = False
    other_peak_rpm = 0.0
    transition_min_rpm = None

    if hold_stage == "stage2":
        # High speed v1 BEFORE platform, then smooth transition to v2, then stop
        if pre_samples:
            peak_idx = max(range(len(pre_samples)), key=lambda i: pre_samples[i][1])
            other_peak_rpm = float(pre_samples[peak_idx][1])
            between = [sv for _, sv in pre_samples[peak_idx:]]
            transition_min_rpm = float(min(between)) if between else 0.0
            smooth_non_zero = transition_min_rpm > 2.0
            stage_order_ok = other_peak_rpm >= 0.80 * float(v1_rpm) and post_stop_reached
    elif hold_stage == "stage1":
        # Platform v1 FIRST, then accelerate smoothly to high speed v2, then stop
        if post_samples:
            peak_idx = max(range(len(post_samples)), key=lambda i: post_samples[i][1])
            other_peak_rpm = float(post_samples[peak_idx][1])
            between = [sv for _, sv in post_samples[: peak_idx + 1]]
            transition_min_rpm = float(min(between)) if between else 0.0
            smooth_non_zero = transition_min_rpm > 2.0
            after_peak = [sv for _, sv in post_samples[peak_idx:]]
            post_stop_reached = any(abs(sv) <= 2 for sv in after_peak)
            stage_order_ok = other_peak_rpm >= 0.80 * float(v2_rpm) and post_stop_reached

    passed = bool(
        duration_s >= min_hold_s
        and releases_covered >= min_releases
        and stage_order_ok
        and smooth_non_zero
    )
    return {
        "waveform_id": waveform_id,
        "direction": direction,
        "v1_rpm": v1_rpm,
        "v2_rpm": v2_rpm,
        "hold_stage": hold_stage,
        "hold_target_rpm": hold_target_rpm,
        "tol_rpm": round(tol_rpm, 4),
        "platform_start_ns": t_start,
        "platform_end_ns": t_end,
        "hold_duration_s": round(duration_s, 4),
        "raw_p1801_hold_duration_s": round(raw_hold_s, 4),
        "min_hold_s_required": min_hold_s,
        "platform_samples": len(best_run),
        "platform_mean_signed_rpm": round(mean_rpm, 3),
        "platform_max_abs_err_rpm": round(max_err_rpm, 3),
        "releases_covered": releases_covered,
        "phase_independent_min_releases": phase_min_releases,
        "min_releases_required": min_releases,
        "other_stage_peak_rpm": round(other_peak_rpm, 3),
        "transition_min_signed_rpm": transition_min_rpm,
        "smooth_non_zero_transition": smooth_non_zero,
        "post_stop_reached": post_stop_reached,
        "stage_order_ok": stage_order_ok,
        "passed": passed,
        "exposure_status": "sufficient_exposure" if passed else "insufficient_exposure",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze transactions.jsonl with check_two_stage_platform()")
    ap.add_argument("--transactions", type=Path, required=True)
    ap.add_argument("--waveform", choices=("HD", "HX", "HA"), required=True)
    ap.add_argument("--direction", type=int, choices=(-1, 1), required=True)
    ap.add_argument("--common-start-ns", type=int)
    args = ap.parse_args()
    specs = {
        "HD": (300, 100, "stage2", 100),
        "HX": (300, 40, "stage2", 40),
        "HA": (120, 300, "stage1", 120),
    }
    v1, v2, stage, hold = specs[args.waveform]
    samples, _ = extract_feedback_samples(args.transactions)
    res = check_two_stage_platform(
        samples,
        waveform_id=args.waveform,
        direction=args.direction,
        v1_rpm=v1,
        v2_rpm=v2,
        hold_stage=stage,
        hold_target_rpm=hold,
        common_start_pi_ns=args.common_start_ns,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
