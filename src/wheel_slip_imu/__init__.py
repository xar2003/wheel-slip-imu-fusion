"""Wheel-Slip-IMU-Fusion: Causal transaction-clock wheel-inertial displacement estimation
with deterministic fail-passive safety interlock (MST reproducible release).
"""
from .models_frozen import ALL_17_MODELS, WHEEL_SCALE_B1, load_frozen_configs, predict_replay_dict
from .fail_passive_interlock import (
    FailPassiveInterlockWrapper,
    IncrementalC2C3Engine,
    SPEC_V1_B1_TUNED_CONFIG,
    SPEC_V1_CONFIG,
    validate_receipt_sequence,
)

__all__ = [
    "ALL_17_MODELS",
    "WHEEL_SCALE_B1",
    "load_frozen_configs",
    "predict_replay_dict",
    "FailPassiveInterlockWrapper",
    "IncrementalC2C3Engine",
    "SPEC_V1_B1_TUNED_CONFIG",
    "SPEC_V1_CONFIG",
    "validate_receipt_sequence",
]
__version__ = "2.0.0"
