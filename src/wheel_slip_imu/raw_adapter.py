"""Raw, read-only Pi-monotonic input for the frozen transaction-clock physics.

RawRun takes paths or explicit pre-registered metadata, never a slot number.
iter_ticks yields each release before reading the next release's observations.
"""
from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from . import aligned_physics as P

REPO_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = REPO_ROOT / "weights" / "calibration" / "tri_imu_calibration_F0.json"
WHEEL_SCALE = 1.0069184994201723
MM_PER_COUNT = 49.791026702850466 / 131072
MAX_AGE_NS = 350_000_000
FIRST_NS = 1_600_000_000
PERIOD_NS = 200_000_000
MODEL_FIELDS = ("q_abs", "s", "h", "interval_prev", "lag_left", "lag_right", "I", "J",
                "valid", "map_lag_dv", "map_lag_support", "direct_dv", "direct_valid")
GEOMETRY = MODEL_FIELDS[:6]


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


@dataclass(frozen=True)
class RawRun:
    servo: Path
    imu: Path
    origin_ns: int
    end_ns: int
    pi_boot: str
    esp_boot: str
    layout: str
    prior_bias: Path | None = None

    @classmethod
    def from_dirs(cls, field_dir, joint_dir=None):
        """Resolve one acquisition only. Both paths may be the same directory."""
        field_dir = Path(field_dir)
        joint_dir = field_dir if joint_dir is None else Path(joint_dir)
        if (field_dir / "servo.jsonl").is_file():
            qc = read_json(field_dir / "continuous_qc.json")
            if qc["servo_clock_domain"] != "pi_monotonic_ns_native":
                raise ValueError("Encoder source is not in the native Pi clock domain")
            origin, end = qc["common_start_pi_ns"], qc["common_end_pi_ns"]
            pi_boot, esp_boot = qc["pi_boot"], qc["boot"]
            servo, bias, layout = field_dir / "servo.jsonl", field_dir / "bias_applied.json", "formal"
        else:
            session = read_json(field_dir / "session.json")
            if session["pi_clock"] != "monotonic_ns":
                raise ValueError("Static sidecar does not use the Pi monotonic clock")
            overlap = session["overlap"]
            origin, end = overlap["clock_bound_common_start_ns"], overlap["clock_bound_common_end_ns"]
            pi_boot, esp_boot = session["host_boot_id"], overlap["imu_boot_id"]
            servo, bias, layout = field_dir / "servo_transactions.jsonl", None, "static_sidecar"
        imu = joint_dir
        if not (imu / "clock.json").is_file():
            matches = list((joint_dir / "imu").glob("*/clock.json"))
            if len(matches) != 1:
                raise ValueError("Need one unambiguous IMU capture directory")
            imu = matches[0].parent
        recorded_id = qc["raw"] if layout == "formal" else Path(session["joint_path"]).name
        capture_root = imu.parent.parent if imu.parent.name == "imu" else joint_dir
        if capture_root.name != recorded_id:
            raise ValueError("Sidecar references a different joint acquisition")
        if layout == "static_sidecar" and imu.name != overlap["imu_directory"]:
            raise ValueError("Static sidecar references a different IMU recording")
        return cls(servo, imu, int(origin), int(end), pi_boot, esp_boot, layout, bias)


class Envelopes:
    """One record of timestamp lookahead; bodies enter decoding only at cutoff."""
    def __init__(self, file, key):
        self.file = file
        self.key = key
        self.next = None
        self.eof = False  # explicit end of live T epoch
        self.partial = b""
        self.last = -1

    def through(self, limit):
        while not self.eof:
            if self.next is None:
                line = self.file.readline()
                if not line:
                    break
                line = self.partial + line
                if not line.endswith(b"\n"):
                    self.partial = line
                    break
                self.partial = b""
                self.next = json.loads(line)
            stamp = int(self.key(self.next) if callable(self.key) else self.next[self.key])
            if stamp < self.last:
                raise ValueError("Regressing host log clock")
            if stamp > limit:
                break
            event, self.next, self.last = self.next, None, stamp
            yield event


class Wire:
    """Decode only live REC1 T replies from the current B epoch, never G data."""
    def __init__(self, stream, boot):
        self.source = Envelopes(stream, "pc_monotonic_ns")
        self.boot = boot
        self.nonce = None
        self.fragment = bytearray()
        self.seen = {}
        self.frames = 0
        self.last_decoded_ns = None

    def through(self, cutoff):
        for event in self.source.through(cutoff):
            direction = event["direction"]
            if direction == "disconnect":
                self.fragment.clear()
                continue
            payload = bytes.fromhex(event["hex"])
            if direction == "tx":
                if payload.startswith((b"@REC1 E", b"@REC1 G")):
                    self.source.eof = True
                    break
                continue
            if direction != "rx":
                continue
            self.fragment.extend(payload)
            while b"\n" in self.fragment:
                packet, _, self.fragment = self.fragment.partition(b"\n")
                msg = json.loads(packet)
                op = msg.get("op")
                if op not in ("B", "T") or not msg.get("ok"):
                    continue
                if msg["boot_id"] != self.boot:
                    raise ValueError("Unexpected ESP boot in recording")
                if op == "B":
                    if self.nonce is not None and self.nonce != msg["nonce"]:
                        raise ValueError("Multiple acquisition epochs")
                    self.nonce = msg["nonce"]
                    continue
                if self.nonce is None or self.nonce != msg["nonce"]:
                    raise ValueError("T reply outside the recording epoch")
                received = int(event["pc_monotonic_ns"])
                self.last_decoded_ns = received
                for row in msg["records"]:
                    seq, source_seq, esp_us, config, ch, kind, hexd = row
                    if kind != 3:
                        continue
                    if (config != 7101 or ch not in (1, 2, 3) or seq <= 0 or
                            source_seq <= 0 or esp_us < 0):
                        raise ValueError("Malformed native 03 record")
                    if seq in self.seen:
                        if self.seen[seq] != row:
                            raise ValueError("Conflicting retransmission")
                        continue
                    raw = bytes.fromhex(hexd)
                    if (len(raw) != 19 or raw[:4] != bytes.fromhex("5555030e") or
                            sum(raw[:-1]) & 255 != raw[-1]):
                        raise ValueError("Invalid 03 header/length/checksum")
                    self.seen[seq] = row
                    self.frames += 1
                    yield ch, seq, esp_us, received, struct.unpack_from("<3h", raw, 4)


class Encoder:
    def __init__(self, stream, run):
        self.formal = run.layout == "formal"
        # A feedback reply is already complete at pi_receive_ns. Its JSONL
        # append often follows several microseconds later on the same Pi.
        def first_available(event):
            if event["kind"] == "feedback":
                return event["data"]["pi_receive_ns"]
            return event["pi_log_ns"]
        self.source = Envelopes(stream, first_available if self.formal else "pi_ns")
        self.boot = run.pi_boot
        self.best = None
        self.ids = {}
        self.clock_verified = not self.formal

    def latest(self, cutoff):
        for event in self.source.through(cutoff):
            data = event["data"] if self.formal else event
            kind = event["kind"] if self.formal else "transaction"
            if kind == "clock_domain":
                if data["pi_boot"] != self.boot or data["domain"] != "pi_monotonic_ns_native":
                    raise ValueError("Encoder boot/domain mismatch")
                self.clock_verified = True
                continue
            if kind == "feedback":
                value = data["value"]
                if value["pi_boot"] != self.boot:
                    raise ValueError("Feedback boot mismatch")
                interval = value["feedback"]["encoder_counts_interval"]
                count = value["feedback"]["encoder_counts"]
                arrival = data["pi_receive_ns"]
            elif kind == "transaction" and data["event"] == "receive" and data["crc_valid"]:
                raw = bytes.fromhex(data["rx"])
                if len(raw) != 11 or raw[:5] != bytes.fromhex("0103121104"):
                    continue
                count = int.from_bytes(raw[7:9] + raw[5:7], "big", signed=True)
                interval = data
                arrival = event["pi_log_ns"] if self.formal else data["pi_ns"]
            else:
                continue
            tx, end_tx, rx = (int(interval[key]) for key in
                              ("pc_tx_begin_ns", "pc_tx_done_ns", "pc_rx_done_ns"))
            if not self.clock_verified or not tx <= end_tx <= rx <= arrival <= cutoff:
                raise ValueError("Impossible encoder provenance/transaction clock")
            if tx in self.ids:
                if self.ids[tx] != (end_tx, rx, count):
                    raise ValueError("Conflicting encoder identity")
                continue
            self.ids[tx] = (end_tx, rx, count)
            mid = (tx + rx) // 2
            if arrival - mid <= MAX_AGE_NS and (self.best is None or mid > self.best[0]):
                self.best = (mid, tx, int(arrival), count)
        if self.best is None or cutoff - self.best[0] > MAX_AGE_NS:
            return None
        return self.best


class Channel:
    def __init__(self, origin, probe, calibration, offset):
        self.origin = origin
        self.probe = probe
        self.offset = offset
        self.axis = np.asarray(calibration["axis"])
        self.gain = calibration["gain_mm_s2_per_count"]
        self.lag = calibration["lag_ms"] * .001
        self.n = 0
        self.data = np.empty((3, 1024), dtype=float)
        self.last_received_ns = -1
        self.bias = 0.
        self.limit = np.nan

    def append(self, seq, esp_us, arrival, xyz):
        # Archived continuous_qc wrote the debiased native axes to five decimals.
        # Static engineering windows have no prior profile; use raw projection
        # and remove its stationary prefix in exactly the same coordinate system.
        axes = xyz if self.offset is None else [
            round(v - bias, 5) for v, bias in zip(xyz, self.offset)]
        value = (axes[0] * self.axis[0] + axes[1] * self.axis[1] + axes[2] * self.axis[2]) * self.gain
        m = (esp_us * 1000 - self.origin - self.probe["offset_esp_minus_pc_ns"]) * 1e-9 - self.lag
        u = (arrival - self.origin) * 1e-9
        if self.n and (self.data[0, self.n-1] > m or self.last_received_ns > arrival):
            raise ValueError("Nonmonotone live channel provenance")
        if self.n == self.data.shape[1]:
            self.data = np.pad(self.data, ((0, 0), (0, self.n)))
        self.data[:, self.n] = (m, u, value - self.bias)
        self.n += 1
        self.last_received_ns = arrival

    def arrays(self):
        return tuple(self.data[:, :self.n])


def initialization(run, clock_probes=None):
    first = run.origin_ns + FIRST_NS
    data = read_json(run.imu / "clock.json") if clock_probes is None else clock_probes
    probes = [p for p in data if int(p["pc_rx_ns"]) <= first]
    if not probes or any(p["boot_id"] != run.esp_boot for p in probes):
        raise ValueError("Missing first-release clock probe or ESP boot mismatch")
    probe = min(probes, key=lambda p: (p["uncertainty_half_ms"], p["pc_rx_ns"]))
    offsets = {i: None for i in (1, 2, 3)}
    bias_available = None
    if run.prior_bias is not None:
        prior = read_json(run.prior_bias)
        bias_available = int(prior["available_pi_ns"])
        if (prior["boot"] != run.esp_boot or prior["pi_boot"] != run.pi_boot or
                bias_available > first or not prior["online_causal_supported"]):
            raise ValueError("Cannot apply bias with missing first-release lineage")
        for ch in offsets:
            entry = prior["channels"][str(ch)]
            if entry["available_pi_ns"] > first:
                raise ValueError("Per-channel bias completed after first release")
            offsets[ch] = entry["offset_counts"][:3]
            if len(offsets[ch]) != 3 or not np.isfinite(offsets[ch]).all():
                raise ValueError("Invalid prior IMU offset")
            bias_available = max(bias_available, entry["available_pi_ns"])
    calibration = {e["channel"]: e for e in read_json(CALIBRATION)["fit"]}
    channels = [Channel(run.origin_ns, probe, calibration[ch], offsets[ch]) for ch in (1, 2, 3)]
    return channels, probe, bias_available


def iter_ticks(run, until_pi_ns=None, shift_ms=0, *, wait_inputs=None, clock_probes=None):
    """Yield (physics, timing, model, ledger) with strictly enclosed live inputs.

    For a live integration supply absolute Pi origin and explicit epoch via
    RawRun. For growing JSONL files wait_inputs(cutoff_ns) must block until
    both writers have committed every complete event up to cutoff_ns. Return
    their minimum committed Pi time. Pass startup probes in memory or in a
    ready clock.json. The offline receipt timings remain null.
    """
    if shift_ms not in (-25, 0, 25):
        raise ValueError("Supported clock perturbations are -25, 0, +25 ms")
    end = min(run.end_ns, run.end_ns if until_pi_ns is None else int(until_pi_ns))
    count = (end - run.origin_ns - FIRST_NS) // PERIOD_NS + 1
    if count <= 0:
        return
    history = []
    last_real = -1
    initial_count = None
    upper = -1
    prefix_arrival_upper = None
    with run.servo.open("rb") as sf, (run.imu / "wire.jsonl").open("rb") as wf:
        encoder, wire = Encoder(sf, run), Wire(wf, run.esp_boot)
        for k in range(count):
            cutoff = run.origin_ns + FIRST_NS + PERIOD_NS * k
            if wait_inputs is not None and wait_inputs(cutoff) < cutoff:
                raise ValueError("Input writers have not committed the requested cutoff")
            if k == 0:
                channels, probe, bias_available = initialization(run, clock_probes)
                upper = max(probe["pc_rx_ns"], bias_available or -1)
            q = 1.6 + .2 * k
            for ch, seq, esp_us, arrival, xyz in wire.through(cutoff):
                channels[ch-1].append(seq, esp_us, arrival, xyz)
            if k == 0:
                if any(ch.n == 0 for ch in channels):
                    raise ValueError("No three-channel live stationary prefix at first publication")
                centered, biases, limits = P.prepare_bank([ch.arrays() for ch in channels], q)
                for ch, centered_ch, bias, limit in zip(channels, centered, biases, limits):
                    ch.bias, ch.limit = bias, limit
                    ch.data[2, :ch.n] = centered_ch[2]
                prefix_arrival_upper = max(ch.last_received_ns for ch in channels)
            event = encoder.latest(cutoff)
            mid, tx, arrival, reading = (-1, -1, None, None) if event is None else event
            if k == 0:
                if reading is None:
                    raise ValueError("No fresh encoder at first release: undefined wheel origin")
                initial_count = reading
            w = np.nan if reading is None or initial_count is None else (
                (reading - initial_count) * MM_PER_COUNT * WHEEL_SCALE)
            new = tx >= 0 and (not history or history[-1]["id"] != tx)
            p = -1
            if tx >= 0 and new and last_real >= 0 and mid > history[last_real]["mid"]:
                p = last_real
            if tx == -1:
                last_real = -1
            elif new:
                last_real = k
            s = np.nan if tx < 0 else (mid - run.origin_ns) * 1e-9
            h = np.nan if p < 0 else (mid-history[p]["mid"]) * 1e-9
            left = right = -1
            if k and history[-1]["p"] >= 0 and history[history[-1]["p"]]["p"] >= 0:
                left, right = history[-1]["p"], k-1
            I, J, direct, lag = [np.full(3, np.nan) for _ in range(4)]
            support, lag_support = np.zeros(3), np.zeros(3)
            for j, ch in enumerate(channels):
                m, _, a = ch.arrays()
                if p >= 0:
                    i0, j0, covered, fresh = P.moments(m, a, ch.n, history[p]["s"], s, ch.limit)
                    support[j] = np.clip(covered / h, 0, 1)
                    if fresh and covered >= h - P.DIRECT_GAP_EPS_S:
                        I[j], J[j] = i0, j0
                        if history[p]["p"] >= 0:
                            prev = history[p]
                            direct[j] = prev["I"][j] - prev["J"][j] / prev["h"] + j0 / h
                if right >= 0:
                    tleft, tright = history[left], history[right]
                    lo, mi, hi = history[tleft["p"]]["s"], tleft["s"], tright["s"]
                    measured = m if shift_ms == 0 else m + shift_ms / 1000
                    i0, j0, c0, _ = P.moments(measured, a, ch.n, lo, mi, P.LAG_FRESH_S)
                    _, j1, c1, _ = P.moments(measured, a, ch.n, mi, hi, P.LAG_FRESH_S)
                    lag_support[j] = np.clip((c0 + c1) / (tleft["h"] + tright["h"]), 0, 1)
                    if lag_support[j] >= P.LAG_SUPPORT_MIN and c0 > 0 and c1 > 0:
                        lag[j] = i0 - j0 / tleft["h"] + j1 / tright["h"]
            valid = np.isfinite(I) & np.isfinite(J)
            dvalid = np.isfinite(direct)
            physics = dict(q_abs=q, s=s, h=h, interval_prev=p, lag_left=left, lag_right=right,
                           I=I, J=J, valid=valid, direct_support=support, direct_dv=direct,
                           direct_valid=dvalid, map_lag_dv=lag, map_lag_support=lag_support)
            arrival_s = (arrival-run.origin_ns)*1e-9 if arrival is not None else np.nan
            timing = dict(q_abs=q, s=s, h=h, new_obs=new, observation_id=tx, arrival=arrival_s)
            model = {key: physics[key] for key in MODEL_FIELDS}
            model.update(w=w, q=q-1.6, wheel_prev=p)
            imu_upper = [ch.last_received_ns for ch in channels]
            upper = max(upper, max(imu_upper), arrival or -1)
            if upper > cutoff:
                raise ValueError("Evidence newer than publication input cutoff")
            ledger = dict(k=k, pi_boot=run.pi_boot, cutoff_pi_ns=cutoff, evidence_arrival_upper_pi_ns=upper,
                          transaction_id=tx, encoder_arrival_pi_ns=arrival,
                          previous_interval_k=p, lag_left_k=left, lag_right_k=right,
                          direct_valid_channels=int(valid.sum()), direct_dv_valid_channels=int(dvalid.sum()),
                          lag_valid_channels=int(np.isfinite(lag).sum()),
                          t03_available_counts=[ch.n for ch in channels],
                          t03_available_upper_pi_ns=imu_upper,
                          prefix_arrival_upper_pi_ns=prefix_arrival_upper,
                          probe_nonce=probe["nonce"], probe_arrival_pi_ns=probe["pc_rx_ns"],
                          prior_bias_available_pi_ns=bias_available, compute_done_pi_ns=None,
                          published_pi_ns=None)
            history.append(dict(p=p, s=s, h=h, mid=mid, id=tx, I=I, J=J))
            yield physics, timing, model, ledger


@dataclass
class Replay:
    obs: dict
    physics: dict
    timing: dict
    ledger: list
    metadata: dict


def replay(run, until_pi_ns=None, shift_ms=0):
    """Collect per-release items from the same iterator used in a streaming replay."""
    records = list(iter_ticks(run, until_pi_ns, shift_ms))
    if not records:
        raise ValueError("No complete publication before requested cutoff")
    physics, timing, obs, ledger = zip(*records)
    def arrays(rows):
        return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    metadata = dict(layout=run.layout, origin_ns=run.origin_ns, end_ns=run.end_ns,
                    raw_inputs=[str(run.servo), str(run.imu/"wire.jsonl"), str(run.imu/"clock.json")],
                    prior_bias=str(run.prior_bias) if run.prior_bias else None, t03_frames=ledger[-1]["t03_available_counts"],
                    probe_nonce=ledger[0]["probe_nonce"], live_wire_protocol="REC1 B/T, complete reply",
                    frozen_g_frames_decoded=0, clock_domain="Pi monotonic ns",
                    arrival_upper_semantics="conservative maximum across consumed encoder, T03, probe and initial bias evidence",
                    compute_publish_evidence="UNKNOWN, offline replays", scale=WHEEL_SCALE)
    return Replay(arrays(obs), arrays(physics), arrays(timing), list(ledger), metadata)


def with_publication_receipt(run, ledger_row, *, pi_boot, compute_done_pi_ns, published_pi_ns):
    """Attach externally measured end-of-compute and publication-ack times."""
    if pi_boot != run.pi_boot or ledger_row["pi_boot"] != pi_boot:
        raise ValueError("Runtime receipt is not from the acquisition Pi boot")
    cutoff = ledger_row["cutoff_pi_ns"]
    expected = run.origin_ns + FIRST_NS + ledger_row["k"] * PERIOD_NS
    if (cutoff != expected or ledger_row["evidence_arrival_upper_pi_ns"] > cutoff
            or type(compute_done_pi_ns) is not int or type(published_pi_ns) is not int
            or not cutoff <= compute_done_pi_ns <= published_pi_ns):
        raise ValueError("Invalid cutoff, evidence or execution timestamps")
    return dict(ledger_row, compute_done_pi_ns=compute_done_pi_ns,
                published_pi_ns=published_pi_ns, publication_pi_boot=pi_boot)
