"""Wheel-Slip-IMU-Fusion: Physics-Guided Causal Wheel-Inertial Displacement Estimation
with Fail-Passive Safety Guard (PG-WIF + FP-Guard).
"""
from .nomenclature import (
    ALL_17_MODELS,
    HEADLINE_7_MODELS,
    MODEL_DISPLAY_NAMES,
    resolve_model_key,
)
from .models_frozen import WHEEL_SCALE_DEV, load_frozen_configs, predict_replay_dict
from .fail_passive_interlock import (
    FP_GUARD_CONFIG,
    FP_GUARD_STRICT_CONFIG,
    FailPassiveInterlockWrapper,
    IncrementalWIFEngine,
    validate_receipt_sequence,
)

__all__ = [
    "ALL_17_MODELS",
    "HEADLINE_7_MODELS",
    "MODEL_DISPLAY_NAMES",
    "resolve_model_key",
    "WHEEL_SCALE_DEV",
    "load_frozen_configs",
    "predict_replay_dict",
    "FailPassiveInterlockWrapper",
    "IncrementalWIFEngine",
    "FP_GUARD_CONFIG",
    "FP_GUARD_STRICT_CONFIG",
    "validate_receipt_sequence",
]
__version__ = "2.1.0"
