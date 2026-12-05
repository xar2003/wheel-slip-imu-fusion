"""Causal, physical, FP-Guard interlock, and pure-NumPy sidecar invariant tests."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wheel_slip_imu.models_frozen import load_frozen_configs, predict_replay_dict
from wheel_slip_imu import fail_passive_interlock as FPI
from wheel_slip_imu import realtime_sidecar as RTS


class TestCausalAndSafetyInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.configs = load_frozen_configs(REPO_ROOT / "weights")
        cls.blind_dir = REPO_ROOT / "data" / "exp4_prospective_blind_benchmark" / "blind_inputs"
        cls.sample_ids = ("R0001", "R0050", "R0120")
        cls.samples = {}
        for rid in cls.sample_ids:
            with np.load(cls.blind_dir / "replays" / f"{rid}.npz", allow_pickle=False) as z:
                cls.samples[rid] = {k: z[k] for k in z.files}

    def _truncate(self, z: dict, k_end: int) -> dict:
        out = {}
        n = len(z["q_abs"])
        for k, v in z.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
                out[k] = v[:k_end].copy()
            else:
                out[k] = v
        return out

    def test_strict_causal_prefix_invariance(self) -> None:
        models = (
            "PG_WIF_FP_Guard",
            "PG_WIF_Ungated",
            "OE_WIF_FP_Guard",
            "Wheel_MLP",
            "Sync_WIF",
            "CF_DZ_Tilt",
            "FDI_Bridge_Tilt",
        )
        z = self.samples["R0001"]
        cut = len(z["q_abs"]) // 2
        z_pre = self._truncate(z, cut)
        for m in models:
            y_full = predict_replay_dict(m, z, self.configs)["y"]
            y_pre = predict_replay_dict(m, z_pre, self.configs)["y"]
            diff = float(np.max(np.abs(y_full[:cut] - y_pre)))
            self.assertLess(diff, 1e-12, f"Prefix invariance violated for {m}: {diff}")

    def test_wheel_mlp_exact_imu_invariance(self) -> None:
        z = self.samples["R0050"]
        z_pert = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in z.items()}
        for k in ("I", "J", "map_lag_dv", "direct_dv"):
            z_pert[k] = np.zeros_like(z_pert[k])
        y0 = predict_replay_dict("Wheel_MLP", z, self.configs)["y"]
        y1 = predict_replay_dict("Wheel_MLP", z_pert, self.configs)["y"]
        self.assertEqual(float(np.max(np.abs(y0 - y1))), 0.0)

    def test_zero_imu_degeneration_to_wheel(self) -> None:
        z = self.samples["R0050"]
        z_no_imu = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in z.items()}
        z_no_imu["map_lag_dv"] = np.full_like(z["map_lag_dv"], np.nan)
        z_no_imu["map_lag_support"] = np.zeros_like(z["map_lag_support"])
        z_no_imu["direct_dv"] = np.full_like(z["direct_dv"], np.nan)
        z_no_imu["direct_valid"] = np.zeros_like(z["direct_valid"], dtype=bool)
        z_no_imu["I"] = np.full_like(z["I"], np.nan)
        z_no_imu["J"] = np.full_like(z["J"], np.nan)
        z_no_imu["valid"] = np.zeros_like(z["valid"], dtype=bool)
        for m in ("PG_WIF_Ungated", "FDI_Bridge_Tilt"):
            y = predict_replay_dict(m, z_no_imu, self.configs)["y"]
            self.assertEqual(float(np.max(np.abs(y - z["w"]))), 0.0, f"{m} did not degenerate to Wheel_Only without IMU")

    def test_fp_guard_receipt_validation_and_passive_zero_emission(self) -> None:
        for rid in self.sample_ids:
            z = self.samples[rid]
            res = predict_replay_dict("PG_WIF_FP_Guard", z, self.configs)
            val = FPI.validate_receipt_sequence(
                res["receipts"],
                expected_pi_boot=str(z["pi_boot_token"]),
                expected_esp_boot=str(z["esp_boot_token"]),
                origin_ns=0,
                require_live_timestamps=False,
            )
            self.assertTrue(val["passed"], f"Receipt validation failed on {rid}: {val['violations']}")
            for r in res["receipts"]:
                if r["state_after"] != "ACTIVE":
                    self.assertEqual(r["delta_C"], 0.0)
                    self.assertFalse(r["physical_head_emit"])
                    self.assertFalse(r["residual_mlp_emit"])

    def test_pure_numpy_sidecar_bundle_bit_exact_parity(self) -> None:
        bundle = RTS.read_json(REPO_ROOT / "weights" / "sidecar" / "pg_wif_fp_guard_bundle.json")
        z = self.samples["R0120"]
        ref_y = predict_replay_dict("PG_WIF_Ungated", z, self.configs)["y"]
        eng = RTS.IncrementalC3Engine(bundle["c3_members"])
        got_y = np.empty(len(z["w"]), dtype=np.float64)
        for k in range(len(z["w"])):
            tick = {
                "q_abs": float(z["q_abs"][k]), "w": float(z["w"][k]), "h": float(z["h"][k]),
                "interval_prev": int(z["interval_prev"][k]), "wheel_prev": int(z["wheel_prev"][k]),
                "lag_left": int(z["lag_left"][k]), "lag_right": int(z["lag_right"][k]),
                "map_lag_dv": z["map_lag_dv"][k], "map_lag_support": z["map_lag_support"][k],
                "direct_dv": z["direct_dv"][k], "direct_valid": z["direct_valid"][k],
            }
            got_y[k] = float(z["w"][k]) - eng.step(tick)["raw_C_ens"]
        self.assertLess(float(np.max(np.abs(ref_y - got_y))), 1e-12)


if __name__ == "__main__":
    unittest.main()
