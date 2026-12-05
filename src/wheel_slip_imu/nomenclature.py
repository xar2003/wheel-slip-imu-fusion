"""Authoritative canonical nomenclature for the MST manuscript, code, figures, and datasets.

Eliminates all internal development codenames (WS1-WS6, Ch.24-28, AG3-AG5, C2/C3, B1-B3,
F0, T1, bias_v2, spec_v1, PLC V2) across public code, results, figures, and documentation,
while preserving an explicit legacy alias map for historical audit traceability.
"""
from __future__ import annotations

# Canonical model keys (17 frozen models in publication table order)
ALL_17_MODELS: tuple[str, ...] = (
    "PG_WIF_FP_Guard",
    "PG_WIF_FP_Guard_Strict",
    "PG_WIF_Ungated",
    "OE_WIF_FP_Guard",
    "OE_WIF_FP_Guard_Strict",
    "OE_WIF_Ungated",
    "Wheel_Only",
    "Wheel_MLP",
    "Sync_WIF",
    "CF_DZ_Tilt",
    "ESKF_ZUPT_Tilt",
    "FDI_Bridge_Tilt",
    "CF_DZ_NoTilt",
    "ESKF_ZUPT_NoTilt",
    "FDI_Bridge_NoTilt",
    "CF_DZ_Tilt_FP_Guard",
    "FDI_Bridge_Tilt_FP_Guard",
)

HEADLINE_7_MODELS: tuple[str, ...] = (
    "PG_WIF_FP_Guard",
    "PG_WIF_Ungated",
    "PG_WIF_FP_Guard_Strict",
    "OE_WIF_FP_Guard",
    "Wheel_Only",
    "Wheel_MLP",
    "Sync_WIF",
)

# Paper / Figure display names for each canonical model key
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "PG_WIF_FP_Guard": "PG-WIF + FP-Guard",
    "PG_WIF_FP_Guard_Strict": "PG-WIF + FP-Guard (Strict)",
    "PG_WIF_Ungated": "PG-WIF (Ungated)",
    "OE_WIF_FP_Guard": "OE-WIF + FP-Guard",
    "OE_WIF_FP_Guard_Strict": "OE-WIF + FP-Guard (Strict)",
    "OE_WIF_Ungated": "OE-WIF (Ungated)",
    "Wheel_Only": "Wheel-Only",
    "Wheel_MLP": "Wheel-MLP",
    "Sync_WIF": "Sync-WIF",
    "CF_DZ_Tilt": "CF-DZ (Tilt)",
    "ESKF_ZUPT_Tilt": "ESKF-ZUPT (Tilt)",
    "FDI_Bridge_Tilt": "FDI-Bridge (Tilt)",
    "CF_DZ_NoTilt": "CF-DZ (No-Tilt)",
    "ESKF_ZUPT_NoTilt": "ESKF-ZUPT (No-Tilt)",
    "FDI_Bridge_NoTilt": "FDI-Bridge (No-Tilt)",
    "CF_DZ_Tilt_FP_Guard": "CF-DZ (Tilt) + FP-Guard",
    "FDI_Bridge_Tilt_FP_Guard": "FDI-Bridge (Tilt) + FP-Guard",
}

# Historical internal codename -> canonical model key (read-only traceability only)
LEGACY_TO_CANONICAL_MODEL: dict[str, str] = {
    "C3_gated_b1_tuned": "PG_WIF_FP_Guard",
    "C3_gated_spec_v1": "PG_WIF_FP_Guard_Strict",
    "C3_ungated": "PG_WIF_Ungated",
    "C2_gated_b1_tuned": "OE_WIF_FP_Guard",
    "C2_gated_spec_v1": "OE_WIF_FP_Guard_Strict",
    "C2_ungated": "OE_WIF_Ungated",
    "Wheel": "Wheel_Only",
    "C2_wheel": "Wheel_MLP",
    "AG5": "Sync_WIF",
    "P1_with_tilt": "CF_DZ_Tilt",
    "P2_with_tilt": "ESKF_ZUPT_Tilt",
    "P3_with_tilt": "FDI_Bridge_Tilt",
    "P1_no_tilt": "CF_DZ_NoTilt",
    "P2_no_tilt": "ESKF_ZUPT_NoTilt",
    "P3_no_tilt": "FDI_Bridge_NoTilt",
    "P1_with_tilt_gated_b1_tuned": "CF_DZ_Tilt_FP_Guard",
    "P3_with_tilt_gated_b1_tuned": "FDI_Bridge_Tilt_FP_Guard",
}

CANONICAL_TO_LEGACY_MODEL: dict[str, str] = {v: k for k, v in LEGACY_TO_CANONICAL_MODEL.items()}


def resolve_model_key(name: str) -> str:
    """Resolve either a canonical model key or a legacy alias to the canonical key."""
    if name in MODEL_DISPLAY_NAMES:
        return name
    if name in LEGACY_TO_CANONICAL_MODEL:
        return LEGACY_TO_CANONICAL_MODEL[name]
    raise ValueError(f"Unknown model key: {name!r}")
