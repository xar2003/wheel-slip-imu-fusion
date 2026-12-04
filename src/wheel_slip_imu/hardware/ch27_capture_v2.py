#!/usr/bin/env python3
"""Ch27 PLC V2 atomic laser collector, V2 static acceptance check, and ESP 0.7.4 joint capture.

Implements the exact Chapter 25 LaserTelemetryV2 64-slot ring-buffer 3-phase token guard
(Head -> 7-field ID-matched batch -> Stamp == Head, <= 2 s, <= 3 attempts) while keeping
100% backward-compatible laser.jsonl and summary.json schemas for continuous_qc and WS4 raw_adapter.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import ssl
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

from ch27_es3_protocol import ClockSource, DEFAULT_CLOCK, pi_boot_id, save_json
from ch27_site_config import SiteConfig, load_site_config

DB = '"LaserTelemetryV2"'
SCHEMA_SYMBOL = DB + ".Schema"
HEAD_SYMBOL = DB + ".Head"
V1_DISTANCE_SYMBOL = '"激光读数".距离_mm'
V1_FIELDS = {
    "distance_mm": '"激光读数".距离_mm',
    "raw_counts": '"激光距离原始值"',
    "warning": '"激光测量警告"',
    "error": '"激光测量错误"',
}
V2_FIELDS = (
    "RawCounts",
    "DistanceMm",
    "Status0",
    "Status1",
    "UtcRet",
    "UtcYmd",
    "UtcMsOfDay",
)
RING_SIZE = 64
MAX_ATTEMPT_NS = 2_000_000_000
CONSISTENCY_TOL_MM = 1e-7


class PlcRpcError(RuntimeError):
    """Siemens Web API JSON-RPC method-level error."""

    def __init__(self, method: str, code: int | None, message: str = ""):
        self.method = method
        self.code = code
        self.rpc_message = message
        super().__init__(f"{method}: RPC error {code} {message}".strip())


class SnapshotUnavailable(Exception):
    """No complete version-2 publication obtained within allotted attempts."""


def is_unknown_address_error(exc: Exception) -> bool:
    """Strictly match only Siemens JSON-RPC error code 200 (address does not exist)."""
    return isinstance(exc, PlcRpcError) and exc.code == 200


def _check_int(value: Any, low: int, high: int, field: str) -> int:
    if type(value) is not int or not (low <= value <= high):
        raise ValueError(f"{field} outside PLC type/contract: {value!r}")
    return value


def select_version(
    read_one: Callable[[str], Any],
    is_unknown_address: Callable[[Exception], bool],
    *,
    allow_v1: bool = False,
) -> int:
    """Probe schema once per authenticated session; strict V2 unless allow_v1=True."""
    try:
        version = read_one(SCHEMA_SYMBOL)
    except Exception as exc:
        if not allow_v1 or not is_unknown_address(exc):
            raise
        previous = read_one(V1_DISTANCE_SYMBOL)
        if type(previous) not in (int, float) or not math.isfinite(previous):
            raise ValueError("V1 distance probe did not return a finite number")
        return 1
    if type(version) is not int or version != 2:
        raise ValueError(f"Unexpected laser telemetry schema {version!r}")
    return 2


def parse_plc_utc(rc: int, ymd: int, ms: int) -> tuple[str | None, float | None]:
    """Decode PLC RD_SYS_T fields into (iso_utc, unix_epoch_ms); raises on malformed sentinel."""
    _check_int(rc, -32768, 32767, "UtcRet")
    if rc == 0:
        _check_int(ymd, 19700101, 99991231, "UtcYmd")
        _check_int(ms, 0, 86_399_999, "UtcMsOfDay")
        day = date(ymd // 10000, ymd // 100 % 100, ymd % 100)
        dt = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(milliseconds=ms)
        return dt.isoformat(timespec="milliseconds"), dt.timestamp() * 1000.0
    if (ymd, ms) != (0, 0):
        raise ValueError(f"Invalid PLC-clock failure sentinel: UtcRet={rc}, ymd={ymd}, ms={ms}")
    return None, None


def unpack_v2_payload(
    token: int,
    values_by_field: dict[str, Any],
    start_ns: int,
    finish_ns: int,
    *,
    wall_start_ns: int | None = None,
    wall_finish_ns: int | None = None,
    attempts_used: int = 1,
    raw_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate types and evaluate DistanceMm vs RawCounts/10 BEFORE quality flag filtering."""
    raw_fields = [values_by_field.get(f) for f in V2_FIELDS]
    raw, mm, status0, status1, rc, ymd, ms = raw_fields
    field_errors: dict[str, Any] = {}

    try:
        _check_int(raw, -(1 << 31), (1 << 31) - 1, "RawCounts")
    except ValueError as exc:
        field_errors["raw_counts"] = str(exc)
        raw = None

    if type(mm) not in (int, float) or not math.isfinite(mm):
        field_errors["distance_mm"] = f"non_finite_or_invalid_type:{mm!r}"
        mm_val = None
    else:
        mm_val = float(mm)

    try:
        _check_int(status0, 0, 255, "Status0")
    except ValueError as exc:
        field_errors["status0"] = str(exc)
        status0 = None

    try:
        _check_int(status1, 0, 255, "Status1")
    except ValueError as exc:
        field_errors["status1"] = str(exc)
        status1 = None

    plc_utc_iso: str | None = None
    plc_utc_epoch_ms: float | None = None
    try:
        plc_utc_iso, plc_utc_epoch_ms = parse_plc_utc(rc, ymd, ms)
    except ValueError as exc:
        field_errors["plc_utc"] = str(exc)

    diff_mm: float | None = None
    consistency_ok: bool | None = None
    if raw is not None and mm_val is not None:
        diff_mm = mm_val - (raw / 10.0)
        consistency_ok = abs(diff_mm) <= CONSISTENCY_TOL_MM
        if not consistency_ok:
            field_errors["distance_raw_mismatch"] = round(diff_mm, 10)

    warning = None if status0 is None else bool(status0 & 0x01)
    error = None if status0 is None else bool(status0 & 0x10)
    no_meas = None if status1 is None else bool(status1 & 0x80)
    quality_clear = (
        not field_errors
        and consistency_ok is True
        and warning is False
        and error is False
        and no_meas is False
        and mm_val is not None
    )
    row: dict[str, Any] = {
        # Backward-compatible fields for continuous_qc.py & WS4 raw_adapter.py
        "pi_request_ns": int(start_ns),
        "pi_response_ns": int(finish_ns),
        "distance_mm": mm_val,
        "raw_counts": raw,
        "warning": warning,
        "error": error,
        "field_errors": field_errors,
        "quality_flags_clear": quality_clear,
        # Ch25/Ch27 PLC V2 atomic metadata
        "schema": 2,
        "atomic_plc_snapshot_verified": True,
        "guard_passed": True,
        "attempts_used": int(attempts_used),
        "publication_token": int(token),
        "era": int(token) >> 20,
        "publication_in_era": int(token) & 0xFFFFF,
        "slot_index": int(token) % RING_SIZE,
        "status0": status0,
        "status1": status1,
        "device_no_measurement": no_meas,
        "plc_utc_ret": rc if type(rc) is int else None,
        "plc_utc_ymd": ymd if type(ymd) is int else None,
        "plc_utc_ms_of_day": ms if type(ms) is int else None,
        "plc_observed_utc": plc_utc_iso,
        "plc_observed_epoch_ms": plc_utc_epoch_ms,
        "distance_minus_raw_over_10_mm": None if diff_mm is None else round(diff_mm, 10),
        "consistency_ok": consistency_ok,
        "sensor_sample_id": None,
        "sensor_sample_utc": None,
        "pn_data_valid": None,
    }
    if wall_start_ns is not None and wall_finish_ns is not None:
        row["pi_wall_request_ns"] = int(wall_start_ns)
        row["pi_wall_response_ns"] = int(wall_finish_ns)
    if raw_attempts:
        row["rejected_attempts"] = raw_attempts
    return row


def poll_v2_guarded(
    read_one: Callable[[str], Any],
    read_many: Callable[[list[str]], dict[str, Any]],
    *,
    attempts: int = 3,
    max_attempt_ns: int = MAX_ATTEMPT_NS,
    clock: ClockSource = DEFAULT_CLOCK,
    get_session_epoch: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute strict 3-phase V2 snapshot read; retain all rejected attempts & raw reasons."""
    rejected: list[dict[str, Any]] = []
    last_start = clock.monotonic_ns()
    last_wall_start = clock.time_ns()

    for attempt in range(1, attempts + 1):
        start_ns = clock.monotonic_ns()
        wall_start_ns = clock.time_ns()
        last_start, last_wall_start = start_ns, wall_start_ns
        ep0 = get_session_epoch() if get_session_epoch else None

        # Phase 1: read Head
        try:
            head_raw = read_one(HEAD_SYMBOL)
            token = _check_int(head_raw, 0, 0xFFFFFFFF, "Head")
        except Exception as exc:
            rejected.append({"attempt": attempt, "phase": "head", "reason": "head_read_error", "detail": str(exc)})
            continue

        if token == 0:
            rejected.append({"attempt": attempt, "phase": "head", "reason": "head_zero", "head": 0})
            continue
        era = token >> 20
        seq = token & 0xFFFFF
        if era == 0 or seq == 0:
            rejected.append(
                {"attempt": attempt, "phase": "head", "reason": "invalid_publication_token", "head": token}
            )
            continue

        # Phase 2: batch-read 7 payload fields of Slot[token % 64] by JSON-RPC request ID
        slot_idx = token % RING_SIZE
        slot_prefix = f"{DB}.Slot[{slot_idx}]"
        paths = [f"{slot_prefix}.{f}" for f in V2_FIELDS]
        try:
            values = read_many(paths)
            if set(values.keys()) != set(paths):
                raise ValueError("Missing payload paths in batch reply")
        except Exception as exc:
            rejected.append(
                {
                    "attempt": attempt,
                    "phase": "payload_batch",
                    "reason": "payload_field_error",
                    "head": token,
                    "slot_index": slot_idx,
                    "detail": str(exc),
                }
            )
            continue

        # Phase 3: separately read Stamp of the exact same slot
        try:
            stamp_raw = read_one(slot_prefix + ".Stamp")
            stamp = _check_int(stamp_raw, 0, 0xFFFFFFFF, "Stamp")
        except Exception as exc:
            rejected.append(
                {
                    "attempt": attempt,
                    "phase": "stamp",
                    "reason": "stamp_read_error",
                    "head": token,
                    "slot_index": slot_idx,
                    "detail": str(exc),
                }
            )
            continue

        finish_ns = clock.monotonic_ns()
        wall_finish_ns = clock.time_ns()
        ep1 = get_session_epoch() if get_session_epoch else None

        if ep0 != ep1:
            rejected.append(
                {
                    "attempt": attempt,
                    "phase": "guard",
                    "reason": "session_changed_mid_snapshot",
                    "head": token,
                    "stamp": stamp,
                }
            )
            continue
        elapsed_ns = finish_ns - start_ns
        if stamp != token:
            rejected.append(
                {
                    "attempt": attempt,
                    "phase": "guard",
                    "reason": "stamp_mismatch_overwritten",
                    "head": token,
                    "slot_index": slot_idx,
                    "stamp": stamp,
                    "elapsed_ms": round(elapsed_ns / 1e6, 3),
                }
            )
            continue
        if not (0 <= elapsed_ns <= max_attempt_ns):
            rejected.append(
                {
                    "attempt": attempt,
                    "phase": "guard",
                    "reason": "attempt_timeout_gt_2s",
                    "head": token,
                    "slot_index": slot_idx,
                    "stamp": stamp,
                    "elapsed_ms": round(elapsed_ns / 1e6, 3),
                }
            )
            continue

        by_field = {f: values[f"{slot_prefix}.{f}"] for f in V2_FIELDS}
        return unpack_v2_payload(
            token,
            by_field,
            start_ns,
            finish_ns,
            wall_start_ns=wall_start_ns,
            wall_finish_ns=wall_finish_ns,
            attempts_used=attempt,
            raw_attempts=rejected or None,
        )

    finish_ns = clock.monotonic_ns()
    wall_finish_ns = clock.time_ns()
    last_reason = rejected[-1]["reason"] if rejected else "snapshot_unavailable"
    return {
        "pi_request_ns": int(last_start),
        "pi_response_ns": int(finish_ns),
        "pi_wall_request_ns": int(last_wall_start),
        "pi_wall_response_ns": int(wall_finish_ns),
        "distance_mm": None,
        "raw_counts": None,
        "warning": None,
        "error": None,
        "field_errors": {"v2_guard": last_reason},
        "quality_flags_clear": False,
        "schema": 2,
        "atomic_plc_snapshot_verified": False,
        "guard_passed": False,
        "attempts_used": int(attempts),
        "publication_token": None,
        "era": None,
        "publication_in_era": None,
        "slot_index": None,
        "status0": None,
        "status1": None,
        "device_no_measurement": None,
        "plc_utc_ret": None,
        "plc_utc_ymd": None,
        "plc_utc_ms_of_day": None,
        "plc_observed_utc": None,
        "plc_observed_epoch_ms": None,
        "distance_minus_raw_over_10_mm": None,
        "consistency_ok": None,
        "sensor_sample_id": None,
        "sensor_sample_utc": None,
        "pn_data_valid": None,
        "rejection_reason": last_reason,
        "rejected_attempts": rejected,
    }


class PlcWebSession:
    """Authenticated TLS Siemens Web API session supporting V2 (default) and optional V1 compat."""

    def __init__(
        self,
        *,
        host: str = "<PLC_ETH_IP>1",
        port: int = 443,
        ca_cert_path: str | Path,
        poll_hz: int = 10,
        allow_v1: bool = False,
        guard_attempts: int = 3,
        guard_max_attempt_s: float = 2.0,
        allowed_users: tuple[str, ...] = ("Userlaser_pi_ro", "laser_pi_ro"),
        clock: ClockSource = DEFAULT_CLOCK,
    ):
        self.host = host
        self.port = port
        self.ca_cert_path = Path(ca_cert_path)
        self.poll_hz = poll_hz
        self.allow_v1 = bool(allow_v1)
        self.guard_attempts = int(guard_attempts)
        self.guard_max_attempt_ns = int(round(guard_max_attempt_s * 1e9))
        self.allowed_users = allowed_users
        self.clock = clock
        self.schema: int | None = None
        self.session_epoch = 0
        self.seq = 0
        self.token: str | None = None
        self.connection_requests = 0
        self.pool: ThreadPoolExecutor | None = None
        self.spare = None
        self.warm_handovers = 0
        self.warm_failures = 0
        self.context = ssl.create_default_context(cafile=str(self.ca_cert_path))
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.link = self.new_connection()

    def new_connection(self) -> http.client.HTTPSConnection:
        return http.client.HTTPSConnection(self.host, self.port, timeout=4, context=self.context)

    def open_spare(self) -> http.client.HTTPSConnection:
        next_link = self.new_connection()
        try:
            next_link.connect()
            return next_link
        except BaseException:
            next_link.close()
            raise

    def schedule_spare(self) -> None:
        # G2 CPU closes HTTP keep-alive after 101 requests; V2 uses 3 requests per poll.
        lead = max(6, math.ceil(4.5 * self.poll_hz))
        if self.spare is None and self.link.sock is not None and self.connection_requests >= 101 - lead:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=1)
            self.spare = self.pool.submit(self.open_spare)

    def _rotate_before_snapshot(self) -> None:
        # Keep all 3 phases of a V2 snapshot on the same socket so 101-req close never splits a guard.
        if self.connection_requests >= 98 and self.spare is not None:
            try:
                old = self.link
                self.link = self.spare.result()
                old.close()
                self.connection_requests = 0
                self.warm_handovers += 1
            except OSError:
                self.warm_failures += 1
            finally:
                self.spare = None

    def exchange(self, calls: list[tuple[str, Any]], batch: bool = False) -> tuple[list[dict[str, Any]], int, int]:
        ops = []
        for name, params in calls:
            self.seq += 1
            item: dict[str, Any] = {"jsonrpc": "2.0", "id": self.seq, "method": name}
            if params is not None:
                item["params"] = params
            ops.append(item)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-Auth-Token"] = self.token
        body = json.dumps(ops if batch else ops[0], ensure_ascii=False).encode("utf-8")
        t0 = self.clock.monotonic_ns()
        if self.link.sock is None:
            self.connection_requests = 0
            if self.spare is not None:
                try:
                    self.link = self.spare.result()
                    self.warm_handovers += 1
                except OSError:
                    self.warm_failures += 1
                finally:
                    self.spare = None
        self.link.request("POST", "/api/jsonrpc", body, headers)
        resp = self.link.getresponse()
        raw = resp.read(32769)
        t1 = self.clock.monotonic_ns()
        self.connection_requests += 1
        if resp.status != 200 or resp.headers.get_content_type() != "application/json" or len(raw) > 32768:
            raise ValueError(f"Unexpected RPC envelope HTTP {resp.status}")
        parsed = json.loads(raw)
        messages = parsed if batch else [parsed]
        if not isinstance(messages, list) or len(messages) != len(ops):
            raise ValueError("RPC reply count mismatch")
        by_id: dict[int, dict[str, Any]] = {}
        for msg in messages:
            if msg.get("jsonrpc") != "2.0" or type(msg.get("id")) is not int or msg["id"] in by_id:
                raise ValueError("RPC reply identity mismatch")
            by_id[msg["id"]] = msg
        return [by_id[o["id"]] for o in ops], t0, t1

    def call(self, name: str, params: Any = None) -> Any:
        replies, _, _ = self.exchange([(name, params)], batch=False)
        msg = replies[0]
        if "error" in msg:
            err = msg["error"]
            raise PlcRpcError(name, err.get("code"), str(err.get("message", "")))
        return msg["result"]

    def read_one(self, symbol: str) -> Any:
        return self.call("PlcProgram.Read", {"var": symbol, "mode": "simple"})

    def read_many(self, symbols: list[str]) -> dict[str, Any]:
        replies, _, _ = self.exchange(
            [("PlcProgram.Read", {"var": sym, "mode": "simple"}) for sym in symbols],
            batch=True,
        )
        out: dict[str, Any] = {}
        for sym, msg in zip(symbols, replies, strict=True):
            if "error" in msg:
                err = msg["error"]
                raise PlcRpcError(f"PlcProgram.Read({sym})", err.get("code"), str(err.get("message", "")))
            out[sym] = msg["result"]
        return out

    def login(self) -> dict[str, Any]:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        once = Path("/run/user") / str(uid) / "laser_telemetry/reader.json"
        path = once if once.is_file() else Path.home() / ".config/laser_telemetry/reader.json"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), "r", encoding="utf-8") as src:
            if hasattr(os, "getuid"):
                st = os.fstat(src.fileno())
                if st.st_uid != os.getuid() or st.st_mode & 0o077:
                    raise RuntimeError("Reader credential access mode is invalid")
            auth = json.load(src)
        user = auth["user"]
        if user not in self.allowed_users:
            raise ValueError(f"Unexpected reader identity: {user!r}")
        if path == once:
            once.unlink()
        self.link.connect()
        peer = hashlib.sha256(self.link.sock.getpeercert(binary_form=True)).hexdigest()
        api_version = self.call("Api.Version")
        self.token = self.call("Api.Login", auth)["token"]
        self.session_epoch += 1
        del auth
        grants = sorted(g["name"] for g in self.call("Api.GetPermissions"))
        if grants != ["read_value"]:
            raise RuntimeError(f"Reader grants differ from expected: {grants}")
        self.schema = select_version(self.read_one, is_unknown_address_error, allow_v1=self.allow_v1)
        return {
            "user": user,
            "grants": grants,
            "peer_sha256": peer,
            "api_version": api_version,
            "negotiated_schema": self.schema,
            "v2_not_exposed": self.schema == 1,
        }

    def poll_v1(self) -> dict[str, Any]:
        wall0 = self.clock.time_ns()
        replies, t0, t1 = self.exchange(
            [("PlcProgram.Read", {"var": sym, "mode": "simple"}) for sym in V1_FIELDS.values()],
            batch=True,
        )
        wall1 = self.clock.time_ns()
        row: dict[str, Any] = {
            "pi_request_ns": t0,
            "pi_response_ns": t1,
            "pi_wall_request_ns": wall0,
            "pi_wall_response_ns": wall1,
            "field_errors": {},
            "schema": 1,
            "atomic_plc_snapshot_verified": False,
            "guard_passed": False,
            "v2_not_exposed": True,
            "sensor_sample_id": None,
            "sensor_sample_utc": None,
            "pn_data_valid": None,
        }
        for field, msg in zip(V1_FIELDS, replies, strict=True):
            v = msg.get("result")
            ok = (
                (type(v) in (float, int) and math.isfinite(v))
                if field == "distance_mm"
                else type(v) is (int if field == "raw_counts" else bool)
            )
            row[field] = v if ok and "error" not in msg else None
            if row[field] is None:
                row["field_errors"][field] = msg.get("error", {}).get("code", "missing_or_invalid_type")
        if row["distance_mm"] is not None and row["raw_counts"] is not None:
            diff = float(row["distance_mm"]) - row["raw_counts"] / 10.0
            row["distance_minus_raw_over_10_mm"] = round(diff, 10)
            row["consistency_ok"] = abs(diff) <= CONSISTENCY_TOL_MM
        else:
            row["distance_minus_raw_over_10_mm"] = None
            row["consistency_ok"] = None
        row["quality_flags_clear"] = (
            not row["field_errors"] and row["warning"] is False and row["error"] is False
        )
        self.schedule_spare()
        return row

    def poll(self) -> dict[str, Any]:
        if self.schema is None:
            raise RuntimeError("Session not logged in / schema not negotiated")
        if self.schema == 1:
            return self.poll_v1()
        self._rotate_before_snapshot()
        row = poll_v2_guarded(
            self.read_one,
            self.read_many,
            attempts=self.guard_attempts,
            max_attempt_ns=self.guard_max_attempt_ns,
            clock=self.clock,
            get_session_epoch=lambda: self.session_epoch,
        )
        self.schedule_spare()
        return row

    def close(self) -> None:
        try:
            if self.token:
                self.call("Api.Logout")
        finally:
            self.link.close()
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            if self.spare is not None:
                try:
                    self.spare.result().close()
                except OSError:
                    self.warm_failures += 1


class TokenTracker:
    """Track V2 publication token monotonicity, duplicates, step diffs, and 200 ms staleness."""

    def __init__(self, *, stale_threshold_ms: float = 200.0):
        self.stale_threshold_ns = int(round(stale_threshold_ms * 1e6))
        self.last_token: int | None = None
        self.last_era: int | None = None
        self.last_seq: int | None = None
        self.last_advance_response_ns: int | None = None
        self.seen_tokens: set[int] = set()
        self.unique_tokens = 0
        self.duplicate_tokens = 0
        self.stale_events = 0
        self.seq_steps: list[int] = []
        self.era_transitions: list[dict[str, int]] = []
        self.regression_or_reuse_errors: list[dict[str, Any]] = []

    def observe(self, row: dict[str, Any]) -> dict[str, Any]:
        if row.get("schema") != 2 or not row.get("guard_passed"):
            return {"token_status": "no_v2_token"}
        tok = int(row["publication_token"])
        era = int(row["era"])
        seq = int(row["publication_in_era"])
        resp_ns = int(row["pi_response_ns"])

        if self.last_token is None:
            self.last_token, self.last_era, self.last_seq = tok, era, seq
            self.last_advance_response_ns = resp_ns
            self.seen_tokens.add(tok)
            self.unique_tokens += 1
            return {"token_status": "initial", "seq_step": 0, "stale": False}

        if tok == self.last_token:
            self.duplicate_tokens += 1
            stale = (resp_ns - self.last_advance_response_ns) > self.stale_threshold_ns
            if stale:
                self.stale_events += 1
            return {"token_status": "duplicate", "seq_step": 0, "stale": stale}

        if tok in self.seen_tokens:
            ev = {"reason": "token_reused", "prev_token": self.last_token, "token": tok, "pi_response_ns": resp_ns}
            self.regression_or_reuse_errors.append(ev)
            return {"token_status": "regression_or_reuse_error", "detail": ev}

        if era == self.last_era:
            if seq > self.last_seq:
                step = seq - self.last_seq
                self.seq_steps.append(step)
                self.last_token, self.last_seq = tok, seq
                self.last_advance_response_ns = resp_ns
                self.seen_tokens.add(tok)
                self.unique_tokens += 1
                return {"token_status": "advanced", "seq_step": step, "stale": False}
            ev = {
                "reason": "seq_regressed_same_era",
                "era": era,
                "prev_seq": self.last_seq,
                "seq": seq,
                "pi_response_ns": resp_ns,
            }
            self.regression_or_reuse_errors.append(ev)
            return {"token_status": "regression_or_reuse_error", "detail": ev}

        expected_next_era = 1 if self.last_era == 4095 else (self.last_era + 1)
        if era == expected_next_era:
            trans = {
                "prev_era": self.last_era,
                "prev_seq": self.last_seq,
                "new_era": era,
                "new_seq": seq,
                "pi_response_ns": resp_ns,
            }
            self.era_transitions.append(trans)
            self.last_token, self.last_era, self.last_seq = tok, era, seq
            self.last_advance_response_ns = resp_ns
            self.seen_tokens.add(tok)
            self.unique_tokens += 1
            return {"token_status": "era_advanced", "era_transition": trans, "stale": False}

        ev = {
            "reason": "unexpected_era_jump",
            "prev_era": self.last_era,
            "prev_seq": self.last_seq,
            "era": era,
            "seq": seq,
            "pi_response_ns": resp_ns,
        }
        self.regression_or_reuse_errors.append(ev)
        return {"token_status": "regression_or_reuse_error", "detail": ev}

    def summary(self) -> dict[str, Any]:
        return {
            "unique_tokens": self.unique_tokens,
            "duplicate_tokens": self.duplicate_tokens,
            "stale_events_gt_threshold": self.stale_events,
            "seq_step_min": min(self.seq_steps) if self.seq_steps else None,
            "seq_step_median": statistics.median(self.seq_steps) if self.seq_steps else None,
            "seq_step_max": max(self.seq_steps) if self.seq_steps else None,
            "era_transitions": self.era_transitions,
            "regression_or_reuse_error_count": len(self.regression_or_reuse_errors),
            "regression_or_reuse_errors": self.regression_or_reuse_errors[:20],
        }


def evaluate_plc_utc_bracketing(
    rows: list[dict[str, Any]],
    *,
    utc_bound_ms: float = 50.0,
    min_samples_per_segment: int = 10,
    plc_rtc_to_commit_bound_ms: float | None = 10.0,
    pi_utc_error_bound_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate PLC - Pi UTC offset intervals across first/middle/last thirds per WS4/WS6.

    Brackets each new token's commit instant between prev.pi_wall_request_ns and
    curr.pi_wall_response_ns, accounting for RD_SYS_T-to-commit bound, 1 ms truncation,
    and Pi UTC synchronization uncertainty.
    """
    valid_rows = [r for r in rows if r.get("schema") == 2 and r.get("guard_passed")]
    if not valid_rows:
        return {"status": "NO_V2_DATA", "passed": False, "bracketed_count": 0}

    rtc_error_rows = [r for r in valid_rows if r.get("plc_utc_ret") != 0 or r.get("plc_observed_epoch_ms") is None]
    rollbacks = 0
    prev_epoch: float | None = None
    for r in valid_rows:
        ep = r.get("plc_observed_epoch_ms")
        if ep is not None:
            if prev_epoch is not None and ep < prev_epoch:
                rollbacks += 1
            prev_epoch = ep

    if plc_rtc_to_commit_bound_ms is None or pi_utc_error_bound_ms is None:
        return {
            "status": "UNKNOWN",
            "passed": False,
            "reason": "Missing explicit plc_rtc_to_commit_bound_ms or pi_utc_error_bound_ms evidence",
            "rtc_error_rows": len(rtc_error_rows),
            "plc_utc_rollbacks": rollbacks,
            "bracketed_count": 0,
        }

    brackets: list[dict[str, float]] = []
    for prev, curr in zip(valid_rows, valid_rows[1:]):
        if curr["publication_token"] == prev["publication_token"]:
            continue
        if curr.get("plc_utc_ret") != 0 or curr.get("plc_observed_epoch_ms") is None:
            continue
        if "pi_wall_request_ns" not in prev or "pi_wall_response_ns" not in curr:
            continue
        t_plc_ms = float(curr["plc_observed_epoch_ms"])
        pi_lo_ms = prev["pi_wall_request_ns"] / 1e6
        pi_hi_ms = curr["pi_wall_response_ns"] / 1e6
        # RD_SYS_T happened in [pi_lo_ms - commit_bound - pi_err, pi_hi_ms + pi_err]
        # True PLC UTC at RD_SYS_T lies in [t_plc_ms, t_plc_ms + 1.0 ms] (truncated ms)
        delta_lo = t_plc_ms - (pi_hi_ms + pi_utc_error_bound_ms)
        delta_hi = (t_plc_ms + 1.0) - (pi_lo_ms - plc_rtc_to_commit_bound_ms - pi_utc_error_bound_ms)
        brackets.append(
            {
                "token": int(curr["publication_token"]),
                "delta_low_ms": round(delta_lo, 4),
                "delta_high_ms": round(delta_hi, 4),
                "interval_width_ms": round(delta_hi - delta_lo, 4),
                "rtt_ms": round((curr["pi_response_ns"] - curr["pi_request_ns"]) / 1e6, 4),
            }
        )

    n = len(brackets)
    t1 = n // 3
    t2 = (2 * n) // 3
    segments = {"first": brackets[:t1], "middle": brackets[t1:t2], "last": brackets[t2:]}
    seg_reports: dict[str, Any] = {}
    all_segments_pass = True

    for name, items in segments.items():
        if len(items) < min_samples_per_segment:
            seg_reports[name] = {
                "count": len(items),
                "min_required": min_samples_per_segment,
                "passed": False,
                "status": "INSUFFICIENT_SAMPLES",
                "reason": "insufficient_bracketable_new_tokens",
            }
            all_segments_pass = False
            continue
        common_lo = max(x["delta_low_ms"] for x in items)
        common_hi = min(x["delta_high_ms"] for x in items)
        if common_lo <= common_hi:
            # Stable offset within segment: check common intersection inside [-utc_bound_ms, +utc_bound_ms]
            seg_ok = (-utc_bound_ms <= common_lo) and (common_hi <= utc_bound_ms)
            overlaps_bound = (common_lo <= utc_bound_ms) and (common_hi >= -utc_bound_ms)
            seg_status = "PASS" if seg_ok else ("REVIEW_REQUIRED_WIDE_BRACKET" if overlaps_bound else "FAIL")
            seg_reports[name] = {
                "count": len(items),
                "mode": "common_intersection",
                "common_interval_ms": [round(common_lo, 4), round(common_hi, 4)],
                "status": seg_status,
                "passed": seg_ok,
            }
        else:
            # Non-overlapping intervals (step/drift): require every individual interval inside [-bound, +bound]
            indiv_ok = all((-utc_bound_ms <= x["delta_low_ms"] and x["delta_high_ms"] <= utc_bound_ms) for x in items)
            seg_reports[name] = {
                "count": len(items),
                "mode": "individual_intervals_nonoverlapping",
                "min_low_ms": round(min(x["delta_low_ms"] for x in items), 4),
                "max_high_ms": round(max(x["delta_high_ms"] for x in items), 4),
                "status": "PASS" if indiv_ok else "FAIL",
                "passed": indiv_ok,
            }
            seg_ok = indiv_ok
        if not seg_ok:
            all_segments_pass = False

    seg_statuses = [s.get("status") for s in seg_reports.values()]
    passed = all_segments_pass and len(rtc_error_rows) == 0 and rollbacks == 0
    if passed:
        overall_status = "PASS"
    elif rollbacks > 0 or len(rtc_error_rows) > 0 or any(s == "FAIL" for s in seg_statuses):
        overall_status = "FAIL"
    elif any(s == "REVIEW_REQUIRED_WIDE_BRACKET" for s in seg_statuses):
        overall_status = "REVIEW_REQUIRED_WIDE_BRACKET"
    else:
        overall_status = "UNKNOWN"
    return {
        "status": overall_status,
        "passed": passed,
        "utc_bound_ms": utc_bound_ms,
        "plc_rtc_to_commit_bound_ms": plc_rtc_to_commit_bound_ms,
        "pi_utc_error_bound_ms": pi_utc_error_bound_ms,
        "bracketed_count": n,
        "rtc_error_rows": len(rtc_error_rows),
        "plc_utc_rollbacks": rollbacks,
        "segments": seg_reports,
    }


class PollStatsV2:
    """Streaming telemetry statistics for both V2 and V1 compat sessions."""

    def __init__(self, *, stale_threshold_ms: float = 200.0):
        self.rtt_ns = array("q")
        self.clear = 0
        self.guard_passed = 0
        self.guard_failed = 0
        self.comparable = 0
        self.mismatches = 0
        self.retries_total = 0
        self.polls_with_retry = 0
        self.timeouts = 0
        self.errors: Counter[str] = Counter()
        self.rejection_reasons: Counter[str] = Counter()
        self.minimum: float | None = None
        self.maximum: float | None = None
        self.tracker = TokenTracker(stale_threshold_ms=stale_threshold_ms)
        self.first_req_ns: int | None = None
        self.last_resp_ns: int | None = None
        self.schema_seen: set[int] = set()

    def observe(self, row: dict[str, Any]) -> dict[str, Any]:
        req = int(row["pi_request_ns"])
        resp = int(row["pi_response_ns"])
        if self.first_req_ns is None:
            self.first_req_ns = req
        self.last_resp_ns = resp
        self.rtt_ns.append(resp - req)
        if row.get("schema") is not None:
            self.schema_seen.add(int(row["schema"]))
        self.clear += int(bool(row.get("quality_flags_clear")))
        self.errors.update(row.get("field_errors", {}).keys())

        if row.get("schema") == 2:
            att = int(row.get("attempts_used", 1))
            if att > 1:
                self.polls_with_retry += 1
                self.retries_total += att - 1
            for rej in row.get("rejected_attempts", []):
                reason = rej.get("reason", "unknown")
                self.rejection_reasons[reason] += 1
                if reason == "attempt_timeout_gt_2s":
                    self.timeouts += 1
            if row.get("guard_passed"):
                self.guard_passed += 1
            else:
                self.guard_failed += 1
                if not row.get("rejected_attempts") and row.get("rejection_reason"):
                    self.rejection_reasons[row["rejection_reason"]] += 1

        if row.get("consistency_ok") is not None:
            self.comparable += 1
            if row["consistency_ok"] is False:
                self.mismatches += 1

        val = row.get("distance_mm")
        if val is not None and math.isfinite(val):
            self.minimum = val if self.minimum is None else min(val, self.minimum)
            self.maximum = val if self.maximum is None else max(val, self.maximum)

        return self.tracker.observe(row)

    def summary(self) -> dict[str, Any]:
        n = len(self.rtt_ns)
        sorted_rtt = sorted(self.rtt_ns)
        p95_ms = None
        max_ms = None
        med_ms = None
        if n:
            med_ms = statistics.median(sorted_rtt) / 1e6
            idx95 = min(n - 1, math.ceil(0.95 * n) - 1)
            p95_ms = sorted_rtt[idx95] / 1e6
            max_ms = sorted_rtt[-1] / 1e6
        span_s = ((self.last_resp_ns - self.first_req_ns) / 1e9) if (self.first_req_ns is not None and self.last_resp_ns is not None and self.last_resp_ns > self.first_req_ns) else 0.0
        return {
            "polls": n,
            "flag_clear_reads": self.clear,
            "guard_passed_reads": self.guard_passed,
            "guard_failed_reads": self.guard_failed,
            "three_phase_completion_rate": round(self.guard_passed / n, 6) if n else None,
            "comparable_reads": self.comparable,
            "distance_raw_mismatches": self.mismatches,
            "mismatch_over_comparable": f"{self.mismatches}/{self.comparable}",
            "retries_total": self.retries_total,
            "polls_with_retry": self.polls_with_retry,
            "retry_rate": round(self.polls_with_retry / n, 6) if n else None,
            "timeout_attempts_gt_2s": self.timeouts,
            "poll_rtt_median_ms": None if med_ms is None else round(med_ms, 4),
            "poll_rtt_p95_ms": None if p95_ms is None else round(p95_ms, 4),
            "poll_rtt_max_ms": None if max_ms is None else round(max_ms, 4),
            "throughput_hz": round(n / span_s, 3) if span_s > 0 else None,
            "distance_range_mm": [self.minimum, self.maximum] if self.minimum is not None else None,
            "field_errors": dict(self.errors),
            "rejection_reasons": dict(self.rejection_reasons),
            "token_stats": self.tracker.summary(),
        }


def compute_overlap(imu: Path, laser_file: Path, boot: str) -> dict[str, Any]:
    """Exact compatibility with host074/capture_laser.py overlap() for continuous_qc & WS4."""
    summary = json.loads((imu / "summary.json").read_bytes())
    if summary.get("host_boot_id") != boot or not summary.get("quality_passed") or not summary.get("board_released"):
        raise ValueError(f"ESP run did not pass: {summary.get('state')} {summary.get('error', '')}")
    windows: dict[tuple[int, int], list[int]] = {}
    with (imu / "imu_time_mapping.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["valid"]:
                continue
            key = (row["channel"], row["wire_id"])
            t = row["pc_read_estimate_ns"]
            if not row["pc_lower_ns"] <= t <= row["pc_upper_ns"] or row["pc_receive_ns"] < row["pc_lower_ns"]:
                raise ValueError("Inconsistent IMU clock bounds")
            bounds = windows.setdefault(key, [t, t, row["pc_upper_ns"], row["pc_lower_ns"]])
            if t < bounds[1]:
                raise ValueError("Nonmonotonic mapped time in IMU stream")
            bounds[1] = t
            bounds[3] = row["pc_lower_ns"]
    if len(windows) != 9:
        raise ValueError("Nine mapped IMU streams required")
    lo = max(b[0] for b in windows.values())
    hi = min(b[1] for b in windows.values())
    robust_lo = max(b[2] for b in windows.values())
    robust_hi = min(b[3] for b in windows.values())
    count = 0
    conservative = 0
    first = last = previous_response = max_gap_ns = None
    with laser_file.open("rb") as src:
        for line in src:
            row = json.loads(line)
            tx, rx = row["pi_request_ns"], row["pi_response_ns"]
            if rx < tx or (previous_response is not None and tx < previous_response):
                raise ValueError("Inconsistent sequential PLC transaction times")
            previous_response = rx
            if lo <= tx <= rx <= hi and row["quality_flags_clear"]:
                count += 1
                conservative += int(robust_lo <= tx <= rx <= robust_hi)
                if last is None:
                    first = rx
                else:
                    max_gap_ns = max(max_gap_ns or 0, rx - last)
                last = rx
    return {
        "imu_directory": imu.name,
        "imu_frames": summary["disk_check"]["rows"],
        "imu_boot_id": summary["boot_id"],
        "imu_release": summary["board_released"],
        "imu_live_frames": summary["ingress"]["live_frames"],
        "imu_nine_stream_span_s": (hi - lo) / 1e9,
        "imu_common_start_ns": lo,
        "imu_common_end_ns": hi,
        "in_window_clear_laser_reads": count,
        "observed_overlap_s": (last - first) / 1e9 if count > 1 else 0.0,
        "max_laser_gap_in_window_ms": max_gap_ns / 1e6 if max_gap_ns is not None else None,
        "clock_bound_common_start_ns": robust_lo,
        "clock_bound_common_end_ns": robust_hi,
        "in_clock_bound_clear_laser_reads": conservative,
    }


def _acquire_capture_lock(root: Path) -> Callable[[], None]:
    root.mkdir(parents=True, exist_ok=True)
    lp = root / "acquisition.lock"
    try:
        import fcntl  # type: ignore[import-not-found]

        fh = lp.open("a")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise RuntimeError(f"Another acquisition owns {lp}") from exc
        return lambda: (fcntl.flock(fh.fileno(), fcntl.LOCK_UN), fh.close())
    except ImportError:
        try:
            fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"Another acquisition owns {lp}") from exc
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        return lambda: lp.unlink(missing_ok=True)


def run_capture(
    cfg: SiteConfig,
    *,
    seconds: int = 12,
    hz: int = 10,
    joint: bool = False,
    allow_v1_compat: bool = False,
    run_dir: Path | None = None,
    session_factory: Callable[[], Any] | None = None,
    esp_launcher: Callable[[Path, int], Any] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
    boot_id: str | None = None,
    emit_stdout: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Run one bounded PLC V2 (or explicit V1 compat) capture, optionally joined with ESP 0.7.4."""
    allow_v1 = bool(allow_v1_compat) or (not cfg.plc_v2_required)
    if cfg.plc_v2_required and allow_v1_compat:
        # Explicit CLI flag overrides site default ONLY with audit flag recorded in report.
        allow_v1 = True

    telemetry_root = Path(cfg.telemetry_root)
    if run_dir is None:
        run_dir = telemetry_root / "runs" / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + secrets.token_hex(3)
        )
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    boot = boot_id or pi_boot_id()
    report: dict[str, Any] = {
        "schema_version": "ch27_capture_v2_summary_v1",
        "host_boot_id": boot,
        "clock": "Pi monotonic_ns",
        "joint_requested": bool(joint),
        "poll_hz_requested": int(hz),
        "seconds_requested": int(seconds),
        "plc": cfg.plc_host,
        "plc_v2_required_by_config": cfg.plc_v2_required,
        "allow_v1_compat_flag": bool(allow_v1_compat),
        "negotiated_schema": None,
        "atomic_plc_snapshot_verified": False,
        "laser_sensor_timestamp_available": False,
        "pn_data_valid": None,
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "passed": False,
    }
    if emit_stdout:
        print(run_dir, flush=True)

    session = (
        session_factory()
        if session_factory is not None
        else PlcWebSession(
            host=cfg.plc_host,
            port=cfg.plc_port,
            ca_cert_path=cfg.plc_ca_cert_path,
            poll_hz=hz,
            allow_v1=allow_v1,
            guard_attempts=cfg.plc_guard_attempts,
            guard_max_attempt_s=cfg.plc_guard_max_attempt_s,
            clock=clock,
        )
    )
    stats = PollStatsV2(stale_threshold_ms=cfg.plc_stale_threshold_ms)
    child = None
    log_fh = None
    missed_slots = 0
    rows_for_utc: list[dict[str, Any]] = []

    try:
        auth = session.login()
        report["authorization"] = auth
        report["negotiated_schema"] = auth.get("negotiated_schema")
        report["v2_not_exposed"] = bool(auth.get("v2_not_exposed", False))
        if report["negotiated_schema"] == 2:
            report["symbols"] = {
                "schema": SCHEMA_SYMBOL,
                "head": HEAD_SYMBOL,
                "slot_fields": list(V2_FIELDS),
                "ring_size": RING_SIZE,
            }
        else:
            report["symbols"] = dict(V1_FIELDS)
            report["atomic_plc_snapshot_verified"] = False

        with (run_dir / "laser.jsonl").open("x", encoding="utf-8") as out:
            start_s = clock.monotonic()
            due = start_s
            while True:
                row = session.poll()
                tok_info = stats.observe(row)
                if tok_info:
                    row.update(tok_info)
                rows_for_utc.append(row)
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                out.flush()

                if len(stats.rtt_ns) == 1:
                    if row["field_errors"]:
                        raise RuntimeError(f"First PLC read incomplete: {row['field_errors']}")
                    if joint:
                        if esp_launcher is not None:
                            child = esp_launcher(run_dir / "imu", seconds)
                        else:
                            active = subprocess.run(
                                ["systemctl", "--user", "is-active", "esp-imu-capture.service"],
                                capture_output=True,
                                text=True,
                                check=False,
                            ).stdout.strip()
                            if active not in ("inactive", "failed", ""):
                                raise RuntimeError(f"ESP port in use or service status unknown: {active}")
                            log_fh = (run_dir / "esp_receiver.log").open("x", encoding="utf-8")
                            child = subprocess.Popen(
                                [
                                    sys.executable,
                                    "-B",
                                    "-u",
                                    str(cfg.esp_receiver_script),
                                    "--bind",
                                    cfg.esp_bind_ip,
                                    "--port",
                                    str(cfg.esp_bind_port),
                                    "--seconds",
                                    str(seconds),
                                    "--data",
                                    str(run_dir / "imu"),
                                ],
                                stdout=log_fh,
                                stderr=subprocess.STDOUT,
                            )

                elapsed = clock.monotonic() - start_s
                if child is not None and child.poll() is not None:
                    if child.returncode:
                        raise RuntimeError(f"ESP receiver exited {child.returncode}")
                    break
                if joint and elapsed > seconds + 100 + 2 * max(0, seconds - 35):
                    raise TimeoutError("ESP joint capture timed out; PLC polls retained")
                if not joint and elapsed >= seconds:
                    break

                due += 1.0 / hz
                now = clock.monotonic()
                if due < now:
                    skipped = int((now - due) * hz) + 1
                    missed_slots += skipped
                    due += skipped / hz
                clock.sleep(max(0.0, due - clock.monotonic()))
            os.fsync(out.fileno())

        if joint:
            folders = list((run_dir / "imu").glob("*/summary.json"))
            if len(folders) != 1:
                raise ValueError(f"ESP run identity ambiguous (found {len(folders)})")
            report["overlap"] = compute_overlap(folders[0].parent, run_dir / "laser.jsonl", boot)

        stat_summary = stats.summary()
        v2_atomic_ok = (
            report["negotiated_schema"] == 2
            and stat_summary["guard_passed_reads"] > 0
            and stat_summary["guard_failed_reads"] == 0
            and stat_summary["distance_raw_mismatches"] == 0
            and stat_summary["token_stats"]["regression_or_reuse_error_count"] == 0
        )
        report["atomic_plc_snapshot_verified"] = bool(v2_atomic_ok)
        if report["negotiated_schema"] == 2:
            report["utc_bracketing"] = evaluate_plc_utc_bracketing(
                rows_for_utc,
                utc_bound_ms=cfg.plc_utc_bound_ms,
                plc_rtc_to_commit_bound_ms=cfg.plc_rtc_to_commit_bound_ms,
                pi_utc_error_bound_ms=cfg.pi_utc_error_bound_ms,
            )

        base_pass = stats.clear == len(stats.rtt_ns) and len(stats.rtt_ns) > 0
        if report["negotiated_schema"] == 2:
            base_pass = base_pass and v2_atomic_ok
        report["passed"] = bool(
            base_pass and (not joint or report["overlap"]["in_window_clear_laser_reads"] >= 2)
        )
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=25)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if log_fh is not None:
            log_fh.close()
        try:
            session.close()
        except Exception as exc:
            report["logout_error_type"] = type(exc).__name__
        report.update(stats.summary())
        report["missed_poll_slots"] = missed_slots
        report["tls_warm_handovers"] = getattr(session, "warm_handovers", 0)
        report["tls_prewarm_failures"] = getattr(session, "warm_failures", 0)
        save_json(run_dir / "summary.json", report)
        if emit_stdout:
            print(json.dumps(report, ensure_ascii=True), flush=True)
    return run_dir, report


def _capture_utc_tight_burst(
    cfg: SiteConfig,
    out_file: Path,
    *,
    min_new_tokens: int = 12,
    max_polls: int = 120,
    session_factory: Callable[[], Any] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
) -> list[dict[str, Any]]:
    """Back-to-back read-only V2 polls (no 100 ms sleep) to tightly bracket PLC UTC commit instants."""
    session = (
        session_factory()
        if session_factory is not None
        else PlcWebSession(
            host=cfg.plc_host,
            port=cfg.plc_port,
            ca_cert_path=cfg.plc_ca_cert_path,
            poll_hz=20,
            allow_v1=False,
            guard_attempts=cfg.plc_guard_attempts,
            guard_max_attempt_s=cfg.plc_guard_max_attempt_s,
            clock=clock,
        )
    )
    rows: list[dict[str, Any]] = []
    new_tokens = 0
    last_tok = None
    try:
        auth = session.login()
        if auth.get("negotiated_schema") != 2:
            raise RuntimeError("UTC tight burst requires PLC V2 (Schema=2)")
        with Path(out_file).open("w", encoding="utf-8") as fh:
            for _ in range(max_polls):
                row = session.poll()
                rows.append(row)
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                if row.get("guard_passed") and row.get("publication_token") is not None:
                    tok = int(row["publication_token"])
                    if last_tok is not None and tok != last_tok:
                        new_tokens += 1
                    last_tok = tok
                if new_tokens >= min_new_tokens:
                    break
    finally:
        session.close()
    return rows


def run_v2_static_check(
    cfg: SiteConfig,
    *,
    out_dir: Path,
    windows: tuple[str, ...] = ("far", "mid", "near"),
    seconds_per_window: int = 65,
    hz: int = 10,
    utc_tight_burst: bool = True,
    session_factory: Callable[[], Any] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
    boot_id: str | None = None,
    interactive_pause: bool = False,
) -> dict[str, Any]:
    """Run WS4/WS6 3-window x 65 s PLC V2 static acceptance verification (strict allow_v1=False)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window_reports: dict[str, Any] = {}
    total_comparable = 0
    total_mismatches = 0
    total_polls = 0
    total_guard_passed = 0
    total_retries = 0
    total_duplicates = 0
    total_stale = 0
    total_regressions = 0
    all_windows_passed = True

    for idx, label in enumerate(windows, start=1):
        if interactive_pause and idx > 1:
            input(f"Move stage safely to '{label}' static position and press Enter to start {seconds_per_window}s V2 check...")
        wdir = out_dir / f"window_{idx:02d}_{label}"
        _, rep = run_capture(
            cfg,
            seconds=seconds_per_window,
            hz=hz,
            joint=False,
            allow_v1_compat=False,
            run_dir=wdir,
            session_factory=session_factory,
            clock=clock,
            boot_id=boot_id,
            emit_stdout=False,
        )
        utc_eval = rep.get("utc_bracketing")
        if utc_tight_burst and rep.get("negotiated_schema") == 2:
            # Per WS4 FIELD_PREP_CHECKLIST §1: use higher polling rate for tight first/mid/last UTC bracketing
            burst_rows: list[dict[str, Any]] = []
            for seg_name in ("first", "middle", "last"):
                burst_rows.extend(
                    _capture_utc_tight_burst(
                        cfg,
                        wdir / f"utc_burst_{seg_name}.jsonl",
                        min_new_tokens=12,
                        session_factory=session_factory,
                        clock=clock,
                    )
                )
            utc_eval = evaluate_plc_utc_bracketing(
                burst_rows,
                utc_bound_ms=cfg.plc_utc_bound_ms,
                min_samples_per_segment=10,
                plc_rtc_to_commit_bound_ms=cfg.plc_rtc_to_commit_bound_ms,
                pi_utc_error_bound_ms=cfg.pi_utc_error_bound_ms,
            )
            utc_eval["source"] = "tight_readonly_burst_3x12"
            utc_eval["raw_10hz_bracketing_status"] = (rep.get("utc_bracketing") or {}).get("status")
        window_reports[label] = {
            "dir": str(wdir),
            "passed": rep["passed"],
            "negotiated_schema": rep["negotiated_schema"],
            "atomic_plc_snapshot_verified": rep["atomic_plc_snapshot_verified"],
            "polls": rep["polls"],
            "guard_passed_reads": rep["guard_passed_reads"],
            "guard_failed_reads": rep["guard_failed_reads"],
            "three_phase_completion_rate": rep["three_phase_completion_rate"],
            "comparable_reads": rep["comparable_reads"],
            "distance_raw_mismatches": rep["distance_raw_mismatches"],
            "mismatch_over_comparable": rep["mismatch_over_comparable"],
            "retry_rate": rep["retry_rate"],
            "retries_total": rep["retries_total"],
            "timeout_attempts_gt_2s": rep["timeout_attempts_gt_2s"],
            "token_stats": rep["token_stats"],
            "poll_rtt_median_ms": rep["poll_rtt_median_ms"],
            "poll_rtt_p95_ms": rep["poll_rtt_p95_ms"],
            "poll_rtt_max_ms": rep["poll_rtt_max_ms"],
            "throughput_hz": rep["throughput_hz"],
            "distance_range_mm": rep["distance_range_mm"],
            "utc_bracketing": utc_eval,
            "failure": rep.get("failure"),
        }
        total_polls += int(rep.get("polls", 0))
        total_guard_passed += int(rep.get("guard_passed_reads", 0))
        total_comparable += int(rep.get("comparable_reads", 0))
        total_mismatches += int(rep.get("distance_raw_mismatches", 0))
        total_retries += int(rep.get("retries_total", 0))
        tstats = rep.get("token_stats") or {}
        total_duplicates += int(tstats.get("duplicate_tokens", 0))
        total_stale += int(tstats.get("stale_events_gt_threshold", 0))
        total_regressions += int(tstats.get("regression_or_reuse_error_count", 0))
        win_ok = (
            rep.get("passed") is True
            and rep.get("negotiated_schema") == 2
            and rep.get("comparable_reads", 0) > 0
            and rep.get("distance_raw_mismatches", 1) == 0
            and int(tstats.get("regression_or_reuse_error_count", 0)) == 0
            and int(tstats.get("stale_events_gt_threshold", 0)) == 0
        )
        window_reports[label]["window_gate_passed"] = win_ok
        if not win_ok:
            all_windows_passed = False

    utc_statuses = [
        (w.get("utc_bracketing") or {}).get("status", "UNKNOWN") for w in window_reports.values()
    ]
    utc_all_pass = all(s == "PASS" for s in utc_statuses)
    utc_summary_status = (
        "PASS" if utc_all_pass else ("UNKNOWN" if any(s == "UNKNOWN" for s in utc_statuses) else "FAIL")
    )

    consolidated = {
        "schema_version": "ch27_v2_static_check_v1",
        "site_id": cfg.site_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "windows_required": list(windows),
        "seconds_per_window": seconds_per_window,
        "poll_hz": hz,
        "total_polls": total_polls,
        "total_guard_passed": total_guard_passed,
        "total_comparable": total_comparable,
        "total_mismatches": total_mismatches,
        "total_mismatch_over_comparable": f"{total_mismatches}/{total_comparable}",
        "total_retries": total_retries,
        "total_duplicate_tokens": total_duplicates,
        "total_stale_events_gt_200ms": total_stale,
        "total_regression_or_reuse_errors": total_regressions,
        "v1_baseline_reference": "886/1950 (136/650, 471/650, 279/650)",
        "same_scan_gate_passed": all_windows_passed and total_comparable > 0 and total_mismatches == 0,
        "utc_sync_status": utc_summary_status,
        "utc_sync_passed": utc_all_pass,
        "overall_passed": all_windows_passed and total_comparable > 0 and total_mismatches == 0 and utc_all_pass,
        "windows": window_reports,
    }
    save_json(out_dir / "v2_static_check_report.json", consolidated)

    lines = [
        "# PLC V2 静态三段验收报告",
        "",
        f"- 站点: `{cfg.site_id}` | 每窗时长: `{seconds_per_window} s @ {hz} Hz`",
        f"- 合计失配 / 可比较: **`{consolidated['total_mismatch_over_comparable']}`**（V1 基线 `886/1950`）",
        f"- 同一扫描门禁: **`{'PASS' if consolidated['same_scan_gate_passed'] else 'FAIL'}`**",
        f"- PLC − Pi UTC 对时判定 (`±{cfg.plc_utc_bound_ms} ms`): **`{utc_summary_status}`**",
        "",
        "| 窗口 | 失配/可比较 | 三阶段完成率 | 重试率 | 重复令牌 | 最大步差 | 陈旧(>200ms) | RTT中位/P95(ms) | UTC判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label in windows:
        w = window_reports[label]
        ts = w.get("token_stats") or {}
        ust = (w.get("utc_bracketing") or {}).get("status", "UNKNOWN")
        lines.append(
            f"| {label} | {w['mismatch_over_comparable']} | {w['three_phase_completion_rate']} | "
            f"{w['retry_rate']} | {ts.get('duplicate_tokens')} | {ts.get('seq_step_max')} | "
            f"{ts.get('stale_events_gt_threshold')} | {w['poll_rtt_median_ms']}/{w['poll_rtt_p95_ms']} | {ust} |"
        )
    (out_dir / "v2_static_check_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return consolidated


def main() -> int:
    ap = argparse.ArgumentParser(description="Ch27 PLC V2 atomic laser & joint ESP 0.7.4 collector")
    ap.add_argument("--site-config", type=Path, required=True)
    ap.add_argument("--allow-unverified-config", action="store_true")
    ap.add_argument("--seconds", type=int, choices=range(5, 71), default=12)
    ap.add_argument("--hz", type=int, choices=range(1, 21), default=10)
    ap.add_argument("--joint", action="store_true", help="Jointly capture PLC V2 laser + ESP 0.7.4 3xIMU")
    ap.add_argument(
        "--allow-v1-compat",
        action="store_true",
        help="Read-only V1 fallback before PLC V2 download; marks atomic_plc_snapshot_verified=false",
    )
    ap.add_argument(
        "--v2-static-check",
        action="store_true",
        help="Run WS4 3-window (far/mid/near) x 65 s strict V2 static acceptance check",
    )
    ap.add_argument("--static-seconds", type=int, default=65)
    ap.add_argument("--static-out-dir", type=Path)
    ap.add_argument("--non-interactive", action="store_true")
    args = ap.parse_args()

    os.umask(0o077)
    cfg = load_site_config(args.site_config, require_verified_install=not args.allow_unverified_config)
    unlock = _acquire_capture_lock(Path(cfg.telemetry_root))
    try:
        if args.v2_static_check:
            if args.allow_v1_compat:
                raise SystemExit("--v2-static-check forbids --allow-v1-compat (strict allow_v1=False)")
            out_dir = args.static_out_dir or (
                Path(cfg.telemetry_root)
                / "v2_static_checks"
                / datetime.now(timezone.utc).strftime("v2_static_%Y%m%dT%H%M%SZ")
            )
            res = run_v2_static_check(
                cfg,
                out_dir=out_dir,
                seconds_per_window=args.static_seconds,
                hz=args.hz,
                interactive_pause=not args.non_interactive,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res["same_scan_gate_passed"] else 2

        _, report = run_capture(
            cfg,
            seconds=args.seconds,
            hz=args.hz,
            joint=args.joint,
            allow_v1_compat=args.allow_v1_compat,
        )
        return 0 if report["passed"] else 2
    finally:
        unlock()


if __name__ == "__main__":
    raise SystemExit(main())
