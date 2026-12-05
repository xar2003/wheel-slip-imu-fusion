#!/usr/bin/env python3
"""Ch27 3-5 span static physical scale check & GUM Type B scale uncertainty calculator.

Implements WS4 FIELD_PREP_CHECKLIST_zh.md Section 2 and WS6 preregistration.json:
  - Captures >= 5 s PLC V2 guard-verified static laser + stationary encoder at each endpoint
  - Records itemized gauge half-width B_ref (without double-counting shared zero) & optical B_L
  - Computes per-span d_ref, d_L, diff, ratio, conservative relative bound
        b_i = (|d_L - d_ref| + B_ref + B_L) / (|d_ref| - B_ref)
    and zero-centered rectangular Type B component
        u_scale(|D|) = |D| * max(b_i) / sqrt(3)
  - Emits scale_check_report.json and scale_check_report.md
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

from daq_capture_atomic_laser import PlcWebSession, PollStatsV2
from daq_es3_protocol import (
    ClockSource,
    DEFAULT_CLOCK,
    MM_PER_COUNT,
    TimedDrive,
    acquire_serial_flock,
    feedback,
    identity_and_config,
    open_ch340_port,
    save_json,
)
from daq_site_config import SiteConfig, load_site_config

REQUIRED_B_REF_KEYS = (
    "resolution_two_ends_mm",
    "gauge_tolerance_mm",
    "alignment_mm",
    "parallax_mm",
    "thermal_mm",
    "cosine_mm",
)


def _is_nonneg_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0


def _is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def summarize_static_laser_rows(rows: list[dict[str, Any]], *, block_s: float = 1.0) -> dict[str, Any]:
    """Summarize >= 5 s of PLC V2 static readings including between-block dispersion."""
    v2_rows = [r for r in rows if r.get("schema") == 2]
    guard_ok = [r for r in v2_rows if r.get("guard_passed")]
    comparable = [r for r in guard_ok if r.get("consistency_ok") is not None]
    mismatches = [r for r in comparable if r.get("consistency_ok") is False]
    clean = [
        r for r in guard_ok
        if r.get("quality_flags_clear") and r.get("distance_mm") is not None and math.isfinite(float(r["distance_mm"]))
    ]
    if len(clean) < 2:
        raise ValueError(f"Insufficient clean V2 static laser rows (found {len(clean)})")

    t0 = int(clean[0]["pi_response_ns"])
    t1 = int(clean[-1]["pi_response_ns"])
    duration_s = (t1 - t0) / 1e9
    ds = [float(r["distance_mm"]) for r in clean]
    raws = [int(r["raw_counts"]) for r in clean if r.get("raw_counts") is not None]

    # Partition into contiguous 1 s time blocks for Type A dispersion without DOF inflation
    blocks: dict[int, list[float]] = {}
    block_ns = int(round(block_s * 1e9))
    for r in clean:
        bidx = (int(r["pi_response_ns"]) - t0) // block_ns
        blocks.setdefault(bidx, []).append(float(r["distance_mm"]))
    block_medians = [statistics.median(vals) for _, vals in sorted(blocks.items()) if vals]
    between_block_std = statistics.stdev(block_medians) if len(block_medians) >= 2 else 0.0

    return {
        "total_rows": len(rows),
        "guard_passed_rows": len(guard_ok),
        "clean_rows": len(clean),
        "comparable_rows": len(comparable),
        "v2_mismatches": len(mismatches),
        "v2_atomic_verified": len(v2_rows) == len(rows) and len(guard_ok) == len(rows) and len(mismatches) == 0,
        "duration_s": round(duration_s, 4),
        "laser_median_mm": round(statistics.median(ds), 6),
        "laser_min_mm": round(min(ds), 6),
        "laser_max_mm": round(max(ds), 6),
        "laser_range_mm": round(max(ds) - min(ds), 6),
        "raw_counts_median": statistics.median(raws) if raws else None,
        "time_block_count": len(block_medians),
        "time_block_medians_mm": [round(x, 6) for x in block_medians],
        "between_block_std_mm": round(between_block_std, 6),
        "first_pi_response_ns": t0,
        "last_pi_response_ns": t1,
    }


def capture_static_endpoint(
    cfg: SiteConfig,
    *,
    duration_s: float = 5.5,
    hz: int = 10,
    read_servo: bool = True,
    session_factory: Callable[[], Any] | None = None,
    port_factory: Callable[[], Any] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
) -> dict[str, Any]:
    """Capture one stopped endpoint: >= 5 s PLC V2 static window + optional stationary encoder."""
    if duration_s < 5.0:
        raise ValueError("Static endpoint capture must be >= 5.0 s per WS4/WS6")

    encoder_samples: list[int] = []
    servo_verified_stopped = False
    if read_servo:
        unlock = acquire_serial_flock(Path(cfg.datum_dir))
        try:
            opener = port_factory if port_factory is not None else (lambda: open_ch340_port(cfg.serial_device))
            with opener() as ser:
                d = TimedDrive(ser, lambda *a, **kw: None, clock=clock)
                identity_and_config(d)
                for _ in range(5):
                    fb = feedback(d)
                    if fb["ptp_enable"] != 0 or fb["jog_enable"] != 0 or fb["alarm"] != 0 or abs(fb["actual_rpm"]) > 1:
                        raise RuntimeError(f"Axis not safely stopped/disabled during static point: {fb}")
                    encoder_samples.append(int(fb["encoder_counts"]))
                    clock.sleep(0.05)
                if max(encoder_samples) - min(encoder_samples) > 100:
                    raise RuntimeError("Encoder moved > 100 counts during static endpoint read")
                servo_verified_stopped = True
        finally:
            unlock()

    session = (
        session_factory()
        if session_factory is not None
        else PlcWebSession(
            host=cfg.plc_host,
            port=cfg.plc_port,
            ca_cert_path=cfg.plc_ca_cert_path,
            poll_hz=hz,
            allow_v1=False,
            guard_attempts=cfg.plc_guard_attempts,
            guard_max_attempt_s=cfg.plc_guard_max_attempt_s,
            clock=clock,
        )
    )
    rows: list[dict[str, Any]] = []
    stats = PollStatsV2(stale_threshold_ms=cfg.plc_stale_threshold_ms)
    try:
        auth = session.login()
        if auth.get("negotiated_schema") != 2:
            raise RuntimeError("Static scale check requires PLC V2 (Schema=2)")
        t_start = clock.monotonic()
        due = t_start
        while True:
            row = session.poll()
            stats.observe(row)
            rows.append(row)
            if clock.monotonic() - t_start >= duration_s:
                break
            due += 1.0 / hz
            clock.sleep(max(0.0, due - clock.monotonic()))
    finally:
        session.close()

    laser_summary = summarize_static_laser_rows(rows)
    return {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "laser": laser_summary,
        "encoder_samples_counts": encoder_samples,
        "encoder_median_counts": statistics.median(encoder_samples) if encoder_samples else None,
        "encoder_range_counts": (max(encoder_samples) - min(encoder_samples)) if encoder_samples else None,
        "servo_verified_stopped": servo_verified_stopped,
        "raw_laser_rows": rows,
    }


def evaluate_scale_check(
    session_doc: dict[str, Any],
    *,
    laser_sign: int = -1,
    mm_per_count: float = MM_PER_COUNT,
    eval_distances_mm: tuple[float, ...] = (50.0, 200.0, 600.0),
) -> dict[str, Any]:
    """Compute per-span scale bounds b_i and rectangular Type B uncertainty u_scale."""
    if laser_sign not in (-1, 1):
        raise ValueError("laser_sign must be -1 or +1")
    gauge = session_doc.get("gauge_metadata") or {}
    warmup_min = session_doc.get("warmup_min")
    spans_in = session_doc.get("spans") or []

    span_results: list[dict[str, Any]] = []
    issues: list[str] = []
    unknown_reasons: list[str] = []

    if not (3 <= len(spans_in) <= 5):
        issues.append(f"Expected 3-5 spans, got {len(spans_in)}")
    if not _is_finite(warmup_min) or float(warmup_min) < 10.0:
        issues.append(f"Warmup must be >= 10 min, got {warmup_min!r}")

    directions_seen: set[int] = set()
    abs_spans_seen: list[float] = []
    valid_bi: list[float] = []

    for idx, sp in enumerate(spans_in, start=1):
        span_id = str(sp.get("span_id", f"S{idx:02d}"))
        start_pt = sp.get("start") or {}
        end_pt = sp.get("end") or {}
        start_laser = start_pt.get("laser") or {}
        end_laser = end_pt.get("laser") or {}

        ref_start = start_pt.get("ref_mm")
        ref_end = end_pt.get("ref_mm")
        if not (_is_finite(ref_start) and _is_finite(ref_end)):
            unknown_reasons.append(f"{span_id}: missing finite ref_mm")
            continue

        d_ref = float(ref_end) - float(ref_start)
        if abs(d_ref) <= 1e-9:
            issues.append(f"{span_id}: zero reference span d_ref=0")
            continue
        direction = 1 if d_ref > 0 else -1
        directions_seen.add(direction)
        abs_spans_seen.append(abs(d_ref))

        l0 = start_laser.get("laser_median_mm")
        l1 = end_laser.get("laser_median_mm")
        if not (_is_finite(l0) and _is_finite(l1)):
            issues.append(f"{span_id}: missing laser median")
            continue

        raw_d_l = float(l1) - float(l0)
        d_l = float(laser_sign) * raw_d_l
        diff_mm = d_l - d_ref
        ratio = d_l / d_ref

        if d_l * d_ref <= 0:
            issues.append(f"{span_id}: laser delta sign ({d_l:.4f}) contradicts d_ref ({d_ref:.4f})")

        # Static window & V2 verification checks
        for tag, pt, linfo in (("start", start_pt, start_laser), ("end", end_pt, end_laser)):
            dur = linfo.get("duration_s", 0.0)
            if not _is_finite(dur) or float(dur) < 5.0:
                issues.append(f"{span_id}.{tag}: static duration {dur!r} < 5.0 s")
            if linfo.get("v2_atomic_verified") is not True or linfo.get("v2_mismatches", 1) != 0:
                issues.append(f"{span_id}.{tag}: PLC V2 atomic verification not passed")
            if not pt.get("photo_ref"):
                issues.append(f"{span_id}.{tag}: missing photo_ref traceability")

        # Optional encoder cross-check
        enc0 = start_pt.get("encoder_median_counts")
        enc1 = end_pt.get("encoder_median_counts")
        d_enc_mm = None
        if _is_finite(enc0) and _is_finite(enc1):
            d_enc_mm = round((float(enc1) - float(enc0)) * mm_per_count, 6)

        # Itemized B_ref calculation (linear conservative sum; no shared-zero double counting)
        b_ref_comp = sp.get("b_ref_components_mm") or {}
        missing_comp = [k for k in REQUIRED_B_REF_KEYS if not _is_nonneg_finite(b_ref_comp.get(k))]
        if missing_comp:
            b_ref = None
            unknown_reasons.append(f"{span_id}: missing/UNKNOWN B_ref components {missing_comp}")
        else:
            b_ref = sum(float(b_ref_comp[k]) for k in REQUIRED_B_REF_KEYS)

        # B_L optical working envelope half-width
        b_l_explicit = sp.get("b_l_mm")
        b_l_basis = sp.get("b_l_basis")
        if _is_nonneg_finite(b_l_explicit):
            b_l = float(b_l_explicit)
            b_l_basis = b_l_basis or "operator_specified_envelope"
        else:
            r0 = start_laser.get("laser_range_mm")
            r1 = end_laser.get("laser_range_mm")
            if _is_nonneg_finite(r0) and _is_nonneg_finite(r1):
                b_l = 0.5 * (float(r0) + float(r1))
                b_l_basis = "observed_endpoint_half_range_sum"
            else:
                b_l = None
                b_l_basis = "UNKNOWN"
                unknown_reasons.append(f"{span_id}: B_L unknown")

        b_i = None
        if b_ref is not None and b_l is not None:
            denom = abs(d_ref) - b_ref
            if denom <= 0:
                issues.append(f"{span_id}: non-positive denominator |d_ref| - B_ref = {denom:.6f}")
            else:
                b_i = (abs(d_l - d_ref) + b_ref + b_l) / denom
                valid_bi.append(b_i)

        span_results.append(
            {
                "span_id": span_id,
                "direction": direction,
                "d_ref_mm": round(d_ref, 6),
                "raw_laser_delta_mm": round(raw_d_l, 6),
                "d_L_mm": round(d_l, 6),
                "d_L_minus_d_ref_mm": round(diff_mm, 6),
                "ratio_d_L_over_d_ref": round(ratio, 8),
                "d_encoder_mm": d_enc_mm,
                "B_ref_components_mm": dict(b_ref_comp),
                "B_ref_mm": None if b_ref is None else round(b_ref, 6),
                "B_L_mm": None if b_l is None else round(b_l, 6),
                "B_L_basis": b_l_basis,
                "b_i": None if b_i is None else round(b_i, 8),
                "b_i_ppm": None if b_i is None else round(b_i * 1e6, 2),
                "start_between_block_std_mm": start_laser.get("between_block_std_mm"),
                "end_between_block_std_mm": end_laser.get("between_block_std_mm"),
                "start_photo_ref": start_pt.get("photo_ref"),
                "end_photo_ref": end_pt.get("photo_ref"),
            }
        )

    if directions_seen != {-1, 1}:
        issues.append(f"Both +1 and -1 directions must be covered, observed {sorted(directions_seen)}")
    if abs_spans_seen and (max(abs_spans_seen) < 1.5 * min(abs_spans_seen)):
        issues.append("Short and long span coverage not clearly separated (recommend ~200 mm and ~600 mm)")

    if unknown_reasons or len(valid_bi) != len(spans_in) or not valid_bi:
        status = "UNKNOWN" if unknown_reasons else "INCONCLUSIVE"
        b_max = None
        u_scale_per_mm = None
        u_scale_eval = {str(int(d)): None for d in eval_distances_mm}
    else:
        b_max = max(valid_bi)
        u_scale_per_mm = b_max / math.sqrt(3.0)
        u_scale_eval = {str(int(d)): round(abs(d) * u_scale_per_mm, 6) for d in eval_distances_mm}
        status = "VERIFIED_WORKING_BOUND" if not issues else "INCONCLUSIVE"

    return {
        "schema_version": "ch27_scale_check_report_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gauge_metadata": gauge,
        "warmup_min": warmup_min,
        "laser_sign": laser_sign,
        "n_spans": len(span_results),
        "directions_covered": sorted(directions_seen),
        "span_abs_range_mm": [round(min(abs_spans_seen), 3), round(max(abs_spans_seen), 3)] if abs_spans_seen else None,
        "independent_scale_status": status,
        "passed": status == "VERIFIED_WORKING_BOUND",
        "b_max": None if b_max is None else round(b_max, 8),
        "b_max_ppm": None if b_max is None else round(b_max * 1e6, 2),
        "distribution_assumption": "zero_centered_rectangular_type_B (u_scale = |D| * b_max / sqrt(3))",
        "u_scale_per_mm": None if u_scale_per_mm is None else round(u_scale_per_mm, 8),
        "u_scale_by_displacement_mm": u_scale_eval,
        "overlap_deduplication_note": (
            "If B_L already includes short-term endpoint optical spread, remove duplicate short-term "
            "optical repeatability when combining into total GUM uncertainty."
        ),
        "scope_note": (
            "Verifies local physical working bound over covered spans/directions only; does not upgrade "
            "a local gauge check into a whole-instrument absolute accuracy certificate."
        ),
        "issues": issues,
        "unknown_reasons": unknown_reasons,
        "spans": span_results,
    }


def render_scale_check_markdown(report: dict[str, Any]) -> str:
    """Render scale_check_report.json to a human-readable Markdown table."""
    lines = [
        "# 第 27 章静态实物相对尺度复核报告",
        "",
        f"- 判定状态: **`{report['independent_scale_status']}`** (`passed={report['passed']}`)",
        f"- 跨距组数: `{report['n_spans']}` | 覆盖方向: `{report['directions_covered']}` | 预热: `{report['warmup_min']} min`",
        f"- 最大保守相对差界 `max(b_i)`: `{report['b_max']}` (`{report['b_max_ppm']} ppm`)",
        f"- 矩形 B 类尺度标准不确定度 `u_scale = |D| · max(b_i) / √3`:",
    ]
    for d_key, u_val in report["u_scale_by_displacement_mm"].items():
        lines.append(f"  - `|D| = {d_key} mm`: `u_scale = {u_val} mm`")
    lines += [
        "",
        "| 组号 | 方向 | d_ref (mm) | d_L (mm) | d_L - d_ref (mm) | 比值 d_L/d_ref | B_ref (mm) | B_L (mm) | B_L 依据 | b_i |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for sp in report["spans"]:
        lines.append(
            f"| {sp['span_id']} | {sp['direction']:+d} | {sp['d_ref_mm']:.4f} | {sp['d_L_mm']:.4f} | "
            f"{sp['d_L_minus_d_ref_mm']:+.4f} | {sp['ratio_d_L_over_d_ref']:.6f} | "
            f"{sp['B_ref_mm']} | {sp['B_L_mm']} | {sp['B_L_basis']} | {sp['b_i']} |"
        )
    if report["issues"] or report["unknown_reasons"]:
        lines += ["", "## 核查提示 / 缺项"]
        for msg in report["unknown_reasons"] + report["issues"]:
            lines.append(f"- {msg}")
    return "\n".join(lines) + "\n"


def write_scale_check_outputs(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scale_check_report.json"
    md_path = out_dir / "scale_check_report.md"
    save_json(json_path, report)
    md_path.write_text(render_scale_check_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Ch27 3-5 span static physical scale check tool")
    ap.add_argument("--site-config", type=Path, required=True)
    ap.add_argument("--allow-unverified-config", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("record-point", help="Capture >=5s PLC V2 static laser + stopped encoder at current point")
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--duration-s", type=float, default=5.5)
    sp.add_argument("--no-servo", action="store_true")

    sc = sub.add_parser("compute", help="Compute scale_check_report.json and .md from recorded session JSON")
    sc.add_argument("--input-json", type=Path, required=True)
    sc.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()
    os.umask(0o077)
    cfg = load_site_config(args.site_config, require_verified_install=not args.allow_unverified_config)
    if args.cmd == "record-point":
        pt = capture_static_endpoint(cfg, duration_s=args.duration_s, hz=cfg.plc_poll_hz, read_servo=not args.no_servo)
        save_json(args.out, pt)
        print(json.dumps({"saved": str(args.out), "laser": pt["laser"], "encoder_median": pt["encoder_median_counts"]}, indent=2))
        return 0
    if args.cmd == "compute":
        doc = json.loads(args.input_json.read_text(encoding="utf-8-sig"))
        rep = evaluate_scale_check(doc, laser_sign=cfg.laser_sign, mm_per_count=cfg.mm_per_count)
        jp, mp = write_scale_check_outputs(args.out_dir, rep)
        print(json.dumps({"report_json": str(jp), "report_md": str(mp), "status": rep["independent_scale_status"], "b_max": rep["b_max"]}, indent=2))
        return 0 if rep["passed"] else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
