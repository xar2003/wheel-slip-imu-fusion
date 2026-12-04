#!/usr/bin/env python3
"""Byte-identical ES3-04BAI-RS RS-232 protocol, safety guards, and native Pi clock adapter.

Preserves byte-for-byte wire compatibility with pi_grid074_20261202:
  - 57600 8N1, station 1, CRC-16/MODBUS (init 0xFFFF, poly 0xA001, little-endian)
  - FC03 read (echoed address, length 7 + 2*N)
  - FC06 single-word write (full echo, length 8)
  - FC10 32-bit low-word-first signed write (length 8 ack)
  - Verified register map only; zero unverified registers
  - Shared serial flock (.tty_owner.lock) compatible with DirectServo / long_route.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

# Verified ES3-04BAI-RS register addresses (group << 8 | number, both decimal)
STATION_REG = 0x0A00
MOTOR_CODE_REG = 0x0118
FIRMWARE_REG = 0x0C0C

SPEED_FEEDBACK = 0x1201   # P18.01, 1 word signed, rpm
FOLLOWING_ERROR = 0x120D  # P18.13, 2 words signed
COMMAND_COUNT = 0x120F    # P18.15, 2 words signed, PTP units
ENCODER = 0x1211          # P18.17, 2 words signed, counts
DI_REGISTER = 0x1215      # P18.21, 1 word unsigned
DRIVE_UPTIME = 0x1219     # P18.25, 2 words unsigned
FAULT = 0x1229            # P18.41, 1 word unsigned

PTP_SPEED = 0x1500        # P21.00, 1 word unsigned, rpm
PTP_ACC = 0x1501          # P21.01, 1 word unsigned, ms/1000rpm
PTP_DEC = 0x1502          # P21.02, 1 word unsigned, ms/1000rpm
PTP_WAIT = 0x1503         # P21.03, 1 word unsigned, ms
POSITIVE_TARGET = 0x1504  # P21.04, 2 words signed, PTP units
PTP_ENABLE = 0x1508       # P21.08
PTP_MODE = 0x150A         # P21.10 (0 = single PTP)
PTP_FORWARD = 0x150B      # P21.11
PTP_REVERSE = 0x150C      # P21.12
PTP_STOP = 0x150D         # P21.13

JOG_SPEED = 0x0504        # P05.04, 1 word unsigned, rpm
STOP_RAMP_MS_REG = 0x0506 # P05.06, 1 word unsigned
JOG_ENABLE = 0x1526       # P21.38
JOG_FORWARD = 0x1527      # P21.39
JOG_REVERSE = 0x1528      # P21.40

HOME_FUNC_REG = 0x0208    # P02.08 (DI8 function, expected 32)
HOME_POL_REG = 0x0212     # P02.18 (DI8 polarity, expected 0)

COUNTS_PER_UNIT = 131072 / 10000
MM_PER_TURN = 49.791026702850466
MM_PER_COUNT = MM_PER_TURN / 131072

CONFIG_ITEMS = (
    ("positive_function", 0x0201, 13),
    ("negative_function", 0x0202, 14),
    ("positive_polarity", 0x020B, 1),
    ("negative_polarity", 0x020C, 1),
    ("force_mode", 0x0B0A, 0),
    ("overtravel_stop_mode", 0x000D, 1),
    ("motor_direction", 0x0001, 0),
)


class BenchError(Exception):
    """Hardware, protocol, safety, or calibration guard failure."""


class ClockSource:
    """Injectable monotonic/wall clock (defaults to native Pi time module)."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def monotonic(self) -> float:
        return self.monotonic_ns() / 1e9

    def time_ns(self) -> int:
        return time.time_ns()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


DEFAULT_CLOCK = ClockSource()


def crc16(payload: bytes) -> bytes:
    """CRC-16/MODBUS: init 0xFFFF, reflected poly 0xA001, low byte first."""
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc.to_bytes(2, "little")


def frame(function: int, address: int, word: int, *, station: int = 1) -> bytes:
    """Build an 8-byte FC03 or FC06 ES3 RS-232 frame with trailing CRC-16/MODBUS."""
    body = bytes((station, function)) + address.to_bytes(2, "big") + word.to_bytes(2, "big")
    return body + crc16(body)


def encode_i32_low_word_first(value: int) -> bytes:
    """Encode 32-bit signed integer as ES3 low-16-bit-word first, big-endian within word."""
    data = int(value).to_bytes(4, "big", signed=True)
    return data[2:4] + data[0:2]


def decode_i32_low_word_first(payload: bytes, *, signed: bool = True) -> int:
    """Decode ES3 4-byte register payload (low 16-bit word first, big-endian within word)."""
    if len(payload) != 4:
        raise ValueError(f"Expected 4-byte 32-bit payload, got {len(payload)} bytes")
    return int.from_bytes(payload[2:4] + payload[0:2], "big", signed=signed)


def build_fc10_position_frame(address: int, value: int, *, station: int = 1) -> tuple[bytes, bytes]:
    """Return (tx_frame, expected_rx_ack) for a 32-bit signed FC10 write."""
    header = bytes((station, 0x10)) + address.to_bytes(2, "big") + b"\x00\x02"
    body = header + b"\x04" + encode_i32_low_word_first(value)
    return body + crc16(body), header + crc16(header)


def pi_boot_id() -> str:
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    if boot_path.is_file():
        return boot_path.read_text(encoding="utf-8").strip()
    return "offline-nonlinux-boot"


def save_json(path: Path, value: Any) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def acquire_serial_flock(root: Path) -> Callable[[], None]:
    """Process-wide lock sharing .tty_owner.lock with legacy pi_direct_servo.py."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lp = root / ".tty_owner.lock"
    try:
        import fcntl  # type: ignore[import-not-found]

        fh = lp.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise BenchError(f"Another process owns servo serial lock: {lp}") from exc

        def _unlock() -> None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

        return _unlock
    except ImportError:
        try:
            fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise BenchError(f"Another process owns servo serial lock: {lp}") from exc
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        return lambda: lp.unlink(missing_ok=True)


def open_ch340_port(device: str, *, baud: int = 57600, timeout: float = 0.12, write_timeout: float = 0.12) -> Any:
    """Open verified CH340 (1a86:7523) USB-RS232 serial port on Raspberry Pi."""
    from serial import Serial  # type: ignore[import-not-found]
    from serial.tools.list_ports import comports  # type: ignore[import-not-found]

    real = os.path.realpath(device)
    matches = [p for p in comports() if os.path.realpath(p.device) == real and (p.vid, p.pid) == (0x1A86, 0x7523)]
    if len(matches) != 1:
        raise BenchError(f"Expected unique CH340 (1a86:7523) on {device}")
    return Serial(real, baud, timeout=timeout, write_timeout=write_timeout)


class TimedDrive:
    """Exact-length ES3 RS-232 transactions with native monotonic timestamps."""

    def __init__(self, port: Any, log: Callable[..., None], *, clock: ClockSource = DEFAULT_CLOCK, station: int = 1):
        self.port = port
        self.log = log
        self.clock = clock
        self.station = station
        self.last_reply_ns = 0
        self.last_interval: dict[str, int] | None = None
        self.intervals: dict[int, dict[str, int]] = {}

    def transaction(self, tx: bytes, response_length: int) -> tuple[bytes, bytes]:
        # >3.5 serial characters at 57600 baud (~0.67 ms -> 1 ms gap). Never pipeline.
        if self.last_reply_ns:
            left = 0.001 - (self.clock.monotonic_ns() - self.last_reply_ns) / 1e9
            if left > 0:
                self.clock.sleep(left)
        if self.port.in_waiting:
            extra = self.port.read(min(self.port.in_waiting, 1024))
            self.log("unexpected_pending_bytes", rx=extra.hex(" "))
            raise BenchError("Unexpected pending bytes before transaction")
        t1 = self.clock.monotonic_ns()
        self.log("send", address=f"0x{int.from_bytes(tx[2:4], 'big'):04X}", tx=tx.hex(" "), pc_tx_begin_ns=t1)
        written = self.port.write(tx)
        if written != len(tx):
            raise BenchError("Incomplete serial write")
        t2 = self.clock.monotonic_ns()
        rx = self.port.read(response_length)
        t3 = self.clock.monotonic_ns()
        self.last_reply_ns = t3
        self.last_interval = {"pc_tx_begin_ns": t1, "pc_tx_done_ns": t2, "pc_rx_done_ns": t3}
        if tx[1] == 3:
            self.intervals[int.from_bytes(tx[2:4], "big")] = dict(self.last_interval)
        valid = len(rx) >= 5 and crc16(rx[:-2]) == rx[-2:]
        self.log("receive", rx=rx.hex(" "), crc_valid=valid, **self.last_interval)
        if not valid:
            raise BenchError("CRC/short response in exact-length transaction")
        if len(rx) != response_length or rx[:2] != tx[:2]:
            raise BenchError("Unexpected response length, function or station")
        return tx, rx

    def exchange(self, function: int, address: int, word: int) -> tuple[bytes, bytes]:
        tx = frame(function, address, word, station=self.station)
        return self.transaction(tx, 7 + 2 * word if function == 3 else 8)

    def read(self, address: int, words: int = 1, signed: bool = False) -> int:
        tx, rx = self.exchange(3, address, words)
        header = tx[:4] + bytes((words * 2,))
        if len(rx) != len(header) + words * 2 + 2 or not rx.startswith(header):
            raise BenchError(f"Unexpected read layout at 0x{address:04X}")
        data = rx[5:-2]
        if words == 2:
            return decode_i32_low_word_first(data, signed=signed)
        return int.from_bytes(data, "big", signed=signed)

    def write(self, address: int, value: int) -> None:
        tx, rx = self.exchange(6, address, value)
        if rx != tx:
            raise BenchError(f"Write acknowledgment mismatch at 0x{address:04X}")

    def write_position(self, address: int, value: int) -> None:
        tx, expected_rx = build_fc10_position_frame(address, value, station=self.station)
        _tx, rx = self.transaction(tx, 8)
        if rx != expected_rx:
            raise BenchError("Position write acknowledgment mismatch")

    def write_setting(self, address: int, words: int, value: int) -> None:
        if words == 1:
            self.write(address, value)
        elif words == 2:
            self.write_position(address, value)
        else:
            raise ValueError(f"Unsupported word width: {words}")

    def expect(self, address: int, expected: int, label: str) -> None:
        actual = self.read(address)
        if actual != expected:
            raise BenchError(f"{label}: expected {expected}, got {actual}")

    def drain_for_stop(self) -> None:
        if self.port.in_waiting:
            data = self.port.read(min(1024, self.port.in_waiting))
            self.log("cleanup_discarded_pending_bytes", rx=data.hex(" "))

    def emergency_stop(self) -> dict[str, Any]:
        """Stop/disable both PTP and JOG even if recorder failed; verify zero speed & disables."""
        evidence: dict[str, Any] = {
            "operations": [],
            "stopped_and_disabled": False,
            "durable_log_guaranteed": False,
        }
        for attempt in range(2):
            for address, value in (
                (PTP_STOP, 1),
                (PTP_ENABLE, 0),
                (JOG_FORWARD, 0),
                (JOG_REVERSE, 0),
                (JOG_ENABLE, 0),
            ):
                try:
                    if self.port.in_waiting:
                        self.port.read(min(self.port.in_waiting, 1024))
                    self.clock.sleep(0.001)
                    tx = frame(6, address, value, station=self.station)
                    self.port.write(tx)
                    rx = self.port.read(8)
                    evidence["operations"].append(
                        {"attempt": attempt, "tx": tx.hex(" "), "rx": rx.hex(" "), "ack_valid": rx == tx}
                    )
                except OSError as error:
                    evidence["operations"].append({"attempt": attempt, "error": str(error)})
            try:
                for address in (PTP_ENABLE, JOG_ENABLE, SPEED_FEEDBACK):
                    if self.port.in_waiting:
                        self.port.read(min(self.port.in_waiting, 1024))
                    self.clock.sleep(0.001)
                    tx = frame(3, address, 1, station=self.station)
                    self.port.write(tx)
                    rx = self.port.read(9)
                    valid = len(rx) == 9 and crc16(rx[:-2]) == rx[-2:] and rx[:5] == tx[:4] + b"\x02"
                    evidence["operations"].append(
                        {"attempt": attempt, "tx": tx.hex(" "), "rx": rx.hex(" "), "valid": valid}
                    )
                    if not valid or rx[5:7] != b"\x00\x00":
                        raise BenchError("Emergency stop readback unconfirmed")
                evidence["stopped_and_disabled"] = True
                break
            except (OSError, BenchError) as error:
                evidence["operations"].append({"attempt": attempt, "error": str(error)})
        self.last_reply_ns = self.clock.monotonic_ns()
        return evidence


def identity_and_config(drive: TimedDrive) -> tuple[dict[str, int], str]:
    """Read drive identity & verified config; returns (config_dict, sha256_fingerprint)."""
    for address, value, name in ((STATION_REG, 1, "station"), (MOTOR_CODE_REG, 1604, "motor"), (FIRMWARE_REG, 1413, "firmware")):
        drive.expect(address, value, name)
    config: dict[str, int] = {}
    for name, address, _expected in CONFIG_ITEMS:
        config[name] = drive.read(address)
    for name, address, expected in (
        ("gear_numerator", 0x0407, 131072),
        ("gear_denominator", 0x0409, 10000),
        ("encoder_resolution", 0x0114, 131072),
    ):
        config[name] = drive.read(address, 2)
        if config[name] != expected:
            raise BenchError(f"Unexpected {name}: {config[name]}")
    config["stop_ramp_ms"] = drive.read(STOP_RAMP_MS_REG)
    config["motor_code"] = 1604
    config["firmware_raw"] = 1413
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return config, fingerprint


def require_test_config(config: dict[str, int]) -> None:
    for name, _address, expected in CONFIG_ITEMS:
        if config[name] != expected:
            raise BenchError(f"{name}: expected {expected}, got {config[name]}")


def load_matching_calibration(path: Path, fingerprint: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("invalidated"):
        raise BenchError(f"Saved reference invalidated; physically revalidate {Path(path).name}")
    if data.get("config_sha256") != fingerprint:
        raise BenchError(f"Configuration changed; revalidate {Path(path).name}")
    return data


def active_limits(raw_di: int, calibration: dict[str, Any]) -> dict[str, bool]:
    if calibration.get("mapping_verified") is not True:
        raise BenchError("Three labeled input states have not been verified")
    normal = calibration["states"]["normal"]["di_raw"]
    return {"positive": bool((raw_di ^ normal) & 1), "negative": bool((raw_di ^ normal) & 2)}


def feedback(drive: TimedDrive) -> dict[str, Any]:
    """Read standard 6-register ES3 feedback snapshot with per-register intervals."""
    result: dict[str, Any] = {}
    for key, addr, n, sign in (
        ("encoder_counts", ENCODER, 2, True),
        ("actual_rpm", SPEED_FEEDBACK, 1, True),
        ("di", DI_REGISTER, 1, False),
        ("alarm", FAULT, 1, False),
        ("ptp_enable", PTP_ENABLE, 1, False),
        ("jog_enable", JOG_ENABLE, 1, False),
    ):
        result[key] = drive.read(addr, n, signed=sign)
        result[key + "_interval"] = drive.intervals[addr].copy()
    return result


def verify_origin(
    drive: TimedDrive,
    config: dict[str, int],
    fingerprint: str,
    calibration: dict[str, Any],
    path: Path,
    *,
    clock: ClockSource = DEFAULT_CLOCK,
) -> dict[str, Any]:
    if calibration.get("home_mapping_verified") is not True:
        raise BenchError("Home clear/active states have not been verified")
    current_home_config = {"function": drive.read(HOME_FUNC_REG), "polarity": drive.read(HOME_POL_REG)}
    if current_home_config != calibration["home_config"]:
        raise BenchError("Home input configuration changed")
    state = {
        "speed_rpm": drive.read(SPEED_FEEDBACK, signed=True),
        "encoder_pulses": drive.read(ENCODER, 2, signed=True),
        "di_raw": drive.read(DI_REGISTER),
        "alarm": drive.read(FAULT),
    }
    drive.log("origin_snapshot", pc_wall_ns=clock.time_ns(), pc_monotonic_ns=clock.monotonic_ns(), **state)
    if state["speed_rpm"] or state["alarm"] or any(active_limits(state["di_raw"], calibration).values()):
        raise BenchError("Origin capture requires stopped, fault-free axis with both limits clear")
    drive.expect(PTP_ENABLE, 0, "PTP disabled")
    drive.expect(JOG_ENABLE, 0, "JOG disabled")
    if (state["di_raw"] ^ calibration["states"]["home_active"]["di_raw"]) & 0x80:
        raise BenchError("Platform home switch is not active")
    for _ in range(2):
        if (drive.read(DI_REGISTER) ^ state["di_raw"]) & 0x83:
            raise BenchError("Home/limit input changed while recording the origin")
    origin = {
        "schema": "es3_operator_origin_v1",
        "config_sha256": fingerprint,
        "config": config,
        "origin_type": "home_switch_confirmed_stationary_pc_offset",
        "home_config": current_home_config,
        "home_mapping_verified": True,
        "encoder_pulses": state["encoder_pulses"],
        "command_raw": drive.read(COMMAND_COUNT, 2, signed=True),
        "drive_uptime_raw": drive.read(DRIVE_UPTIME, 2),
        "safe_span_command_units": [-50000, 50000],
        "pc_wall_ns": clock.time_ns(),
        "pc_monotonic_ns": clock.monotonic_ns(),
    }
    save_json(path, origin)
    drive.log("origin_recorded", path=str(path), **origin)
    return origin


def needs_centre(start: int, delta_ptp: int, origin_enc: int, span_ptp: tuple[int, int] | list[int]) -> bool:
    destination = start + round(delta_ptp * COUNTS_PER_UNIT)
    lo = origin_enc + round(span_ptp[0] * COUNTS_PER_UNIT)
    hi = origin_enc + round(span_ptp[1] * COUNTS_PER_UNIT)
    return not (lo <= destination <= hi)


class RestWindow:
    """Fixed-centre stationary encoder monitor matching release_motion.RestWindow."""

    def __init__(self, *, band_counts: int = 100, max_gap_ns: int = 350_000_000):
        self.band_counts = band_counts
        self.max_gap_ns = max_gap_ns
        self.centre: int | None = None
        self.since: int | None = None
        self.last: int | None = None

    def push(self, t_ns: int, x_counts: int) -> float:
        if self.last is not None and t_ns <= self.last:
            raise ValueError("encoder chronology")
        if (
            self.centre is None
            or abs(x_counts - self.centre) > self.band_counts
            or (self.last is not None and (t_ns - self.last) > self.max_gap_ns)
        ):
            self.since = t_ns
            self.centre = x_counts
        self.last = t_ns
        return (t_ns - self.since) / 1e9


class GuardedRig:
    """Motion guard and released stationary tail handler matching pi_direct_servo.Leg."""

    def __init__(
        self,
        drive: TimedDrive,
        origin: dict[str, Any],
        cal: dict[str, Any],
        cancel: threading.Event,
        log: Callable[..., None],
        publish: Callable[[dict[str, Any]], None],
        *,
        clock: ClockSource = DEFAULT_CLOCK,
        tail_target_s: float = 7.75,
        tail_timeout_s: float = 25.0,
    ):
        self.drive = drive
        self.origin = origin
        self.cal = cal
        self.cancel = cancel
        self.log = log
        self.publish = publish
        self.clock = clock
        self.tail_target_s = tail_target_s
        self.tail_timeout_s = tail_timeout_s

    def guard(self) -> tuple[int, int]:
        if self.cancel.is_set():
            raise BenchError("Stop requested")
        row = feedback(self.drive)
        self.publish(row)
        self.log("feedback", **row)
        if row["alarm"] or any(active_limits(row["di"], self.cal).values()):
            raise BenchError("Drive alarm or travel limit")
        return row["encoder_counts"], row["actual_rpm"]

    def released_tail(self, leg: int, *, target_s: float | None = None) -> None:
        want = self.tail_target_s if target_s is None else float(target_s)
        rest = RestWindow()
        deadline = self.clock.monotonic() + max(self.tail_timeout_s, want + 15.0)
        while self.clock.monotonic() < deadline:
            x, _ = self.guard()
            at = self.drive.intervals[ENCODER]["pc_rx_done_ns"]
            if rest.push(at, x) >= want:
                self.log("released_rest", leg=leg, start_ns=rest.since, end_ns=at)
                return
        raise BenchError("Released stationary tail unsupported")


def move_single_ptp(
    rig: GuardedRig,
    leg: int,
    delta_ptp: int,
    rpm: int,
    acc: int,
    dec: int,
    *,
    allow_inward_recovery: bool = True,
) -> dict[str, Any]:
    """Volatile single-stage relative PTP move with disable-first endpoint action.

    Identical wire sequence, safety checks, and volatile restoration to release_motion.move().
    """
    d = rig.drive
    d.expect(PTP_ENABLE, 0, "released before leg")
    d.expect(JOG_ENABLE, 0, "JOG disabled")
    d.expect(FAULT, 0, "drive status")
    rig.guard()
    command = d.read(COMMAND_COUNT, 2, signed=True)
    start = d.read(ENCODER, 2, signed=True)
    goal = command + delta_ptp
    physical_goal = start + round(delta_ptp * COUNTS_PER_UNIT)
    origin_enc = int(rig.origin["encoder_pulses"])
    span = rig.origin["safe_span_command_units"]
    moving_inward = abs(physical_goal - origin_enc) < abs(start - origin_enc)
    if needs_centre(start, delta_ptp, origin_enc, span) and not (allow_inward_recovery and moving_inward):
        raise BenchError("Leg needs centring before trigger")

    settings = [
        (PTP_MODE, 1, 0),
        (PTP_SPEED, 1, rpm),
        (PTP_ACC, 1, acc),
        (PTP_DEC, 1, dec),
        (PTP_WAIT, 1, 500),
        (POSITIVE_TARGET, 2, goal),
    ]
    changed: list[tuple[int, int, int]] = []
    armed = False
    emergency_evidence = None
    summary: dict[str, Any] = {}
    try:
        for address, words, value in settings:
            old = d.read(address, words, signed=(words == 2))
            if old != value:
                changed.append((address, words, old))
                d.write_setting(address, words, value)
                if d.read(address, words, signed=(words == 2)) != value:
                    raise BenchError("PTP setting verification")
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
            target=goal,
            encoder_start=start,
            command_start=command,
            delta_ptp=delta_ptp,
            physical_goal=physical_goal,
        )
        d.write(PTP_FORWARD, 1)
        deadline = rig.clock.monotonic() + 12.0 + abs(delta_ptp) * 60.0 / (rpm * 10000.0)
        while rig.clock.monotonic() < deadline:
            x, v = rig.guard()
            cmd = d.read(COMMAND_COUNT, 2, signed=True)
            crossed = (x - physical_goal) * (1 if delta_ptp > 0 else -1) >= 0
            if crossed or cmd == goal:
                basis = "measured_position_crossing" if crossed else "end_of_drive_position_command"
                rig.log(
                    "leg_complete",
                    leg=leg,
                    encoder_pulses=x,
                    speed_rpm=v,
                    command=cmd,
                    target=goal,
                    basis=basis,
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
                rig.released_tail(leg)
                summary = {
                    "basis": basis,
                    "encoder_start": start,
                    "encoder_before_release": x,
                    "delta_ptp": delta_ptp,
                    "physical_goal": physical_goal,
                }
                break
        else:
            raise BenchError("PTP command did not complete within the drive transaction window")
    finally:
        cleanup_error: Exception | None = None
        try:
            if armed:
                d.drain_for_stop()
                emergency_evidence = d.emergency_stop()
                rig.log("emergency_stop", **emergency_evidence)
            d.expect(PTP_ENABLE, 0, "released before restoring volatile settings")
            d.expect(JOG_ENABLE, 0, "JOG released before restoring")
            for addr in (PTP_FORWARD, PTP_REVERSE, PTP_STOP):
                if d.read(addr):
                    d.write(addr, 0)
                d.expect(addr, 0, "trigger released")
            for addr, words, old in reversed(changed):
                d.write_setting(addr, words, old)
                if d.read(addr, words, signed=(words == 2)) != old:
                    raise BenchError("PTP setting restoration")
                rig.log("restored_setting", address=f"0x{addr:04X}", value=old)
        except Exception as exc:
            cleanup_error = exc
            rig.log("cleanup_error", message=str(exc))
        if cleanup_error is not None and sys.exc_info()[1] is None:
            raise cleanup_error
    return summary


import sys  # noqa: E402


def verify_datum_file(datum_dir: Path, datum_id: str, current_pi_boot: str) -> dict[str, Any]:
    if not isinstance(datum_id, str) or not re.fullmatch(r"[0-9a-f]{32}", datum_id):
        raise BenchError("Invalid datum token format")
    path = Path(datum_dir) / f"datum_{datum_id}.json"
    if not path.is_file():
        raise BenchError(f"Unknown datum token: {path}")
    origin = json.loads(path.read_bytes())
    if origin.get("datum_id") != datum_id or origin.get("pi_boot") != current_pi_boot:
        raise BenchError("Datum token does not belong to current Pi boot session")
    return origin


def cli_inspect_or_datum(
    *,
    device: str,
    datum_dir: Path,
    calibration_path: Path,
    capture_datum: bool = False,
    port_factory: Callable[[], Any] | None = None,
    clock: ClockSource = DEFAULT_CLOCK,
    boot_id: str | None = None,
) -> dict[str, Any]:
    """Read-only drive check or non-motion DI8 home-switch datum registration."""
    datum_dir = Path(datum_dir)
    datum_dir.mkdir(parents=True, exist_ok=True)
    unlock = acquire_serial_flock(datum_dir)
    cur_boot = boot_id or pi_boot_id()
    try:
        dest = datum_dir / f"io_{uuid.uuid4().hex}.jsonl"
        opener = port_factory if port_factory is not None else (lambda: open_ch340_port(device))
        with opener() as ser, dest.open("x", encoding="utf-8") as fh:
            def log(event: str, **data: Any) -> None:
                now = clock.monotonic_ns()
                print(
                    json.dumps(
                        dict(event=event, pi_ns=now, pc_ns=now, clock_domain="pi_monotonic_ns_native", **data),
                        ensure_ascii=False,
                    ),
                    file=fh,
                    flush=True,
                )

            d = TimedDrive(ser, log, clock=clock)
            cfg, fp = identity_and_config(d)
            fb = feedback(d)
            out: dict[str, Any] = {
                "source": "fresh",
                "identity": fp,
                "config": cfg,
                "port": device,
                "pi_boot": cur_boot,
                "clock_domain": "pi_monotonic_ns_native",
                "feedback": fb,
            }
            if capture_datum:
                require_test_config(cfg)
                cal = load_matching_calibration(calibration_path, fp)
                ident = uuid.uuid4().hex
                path = datum_dir / f"datum_{ident}.json"
                origin = verify_origin(d, cfg, fp, cal, path, clock=clock)
                origin.update(
                    datum_id=ident,
                    pi_boot=cur_boot,
                    port=device,
                    clock_domain="pi_monotonic_ns_native",
                )
                save_json(path, origin)
                out["datum"] = ident
                out["datum_path"] = str(path)
            return out
    finally:
        unlock()


def main() -> int:
    from ch27_site_config import load_site_config

    ap = argparse.ArgumentParser(description="Ch27 ES3 read-only check or DI8 datum capture")
    ap.add_argument("--site-config", type=Path, required=True)
    ap.add_argument("--allow-unverified-config", action="store_true")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="Read-only drive identity & feedback check")
    g.add_argument("--datum", action="store_true", help="Register stationary home-switch datum")
    args = ap.parse_args()
    cfg = load_site_config(args.site_config, require_verified_install=not args.allow_unverified_config)
    res = cli_inspect_or_datum(
        device=cfg.serial_device,
        datum_dir=Path(cfg.datum_dir),
        calibration_path=Path(cfg.calibration_path),
        capture_datum=args.datum,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
