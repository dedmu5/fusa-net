"""
ablation_configs.py — Central registry of ablation study presets for FUSA-Net.

Usage:
    from fusa.training.ablation_configs import build_ablation_config, list_experiments
    from fusa.model import FUSANetConfig

    base = FUSANetConfig(data_dir="/path/to/data", ...)
    config = build_ablation_config(base, dimension="mtl", variant="none")

Mandatory settings enforced on ALL ablation runs (cannot be overridden):
    epochs = 500              # Full convergence
    unfreeze_last_n_layers = 0  # Frozen encoders (proven efficient)
    trainable_cca_projection = False
    random_seed = 42          # Reproducibility
"""
from __future__ import annotations
from dataclasses import replace
from typing import Dict, Any

from fusa.model.config import FUSANetConfig


# ─────────────────────────────────────────────────────────────────────────────
# Mandatory override applied to every ablation run.
# These values are FIXED based on preliminary experiment findings (see thesis).
# ─────────────────────────────────────────────────────────────────────────────
MANDATORY_ABLATION_OVERRIDES: Dict[str, Any] = {
    # ── Training epochs ───────────────────────────────────────────────────────
    "epochs": 500,
    "early_stopping_patience": 30,

    # ── Reproducibility ───────────────────────────────────────────────────────
    "random_seed": 42,

    # ── Encoder freezing (proven: frozen > unfrozen for ablation speed) ───────
    "unfreeze_last_n_layers": 0,
    "trainable_cca_projection": False,

    # ── Batch & optimizer (matched to Phase 1 that achieved ~0.47 R@1) ───────
    # batch_size=512: good compromise between Phase 1 (1024) and ablation speed.
    # With precomputed embeddings, 512 fits easily in GPU memory.
    "batch_size": 512,
    "learning_rate": 5e-5,
    "weight_decay": 0.1,
    "gradient_accumulation_steps": 2,  # effective batch = 1024

    # ── Regularization (matched to Phase 1) ──────────────────────────────────
    "adapter_dropout": 0.3,
    "input_feature_noise_std": 0.01,

    # ── Dataset sampling (Phase 1 used 1 sample/piece) ────────────────────────
    "samples_per_piece": 1,

    # ── Logit scale (Phase 1 used 4.6) ───────────────────────────────────────
    "clamp_logit_scale_max": 4.6,

    # NOTE: disable_cca is NOT mandatory — the init/cca variant needs it False.
    # Each experiment sets it explicitly in its own overrides.
}


# ─────────────────────────────────────────────────────────────────────────────
# MTL Weight Profiles
# ─────────────────────────────────────────────────────────────────────────────

# Default weights from FUSANetConfig
_MTL_DEFAULT_WEIGHTS = {
    "weight_mtl_key": 0.5,
    "weight_mtl_register": 0.3,
    "weight_mtl_polyphony": 0.4,
    "weight_mtl_density": 0.3,
    "weight_mtl_num_notes": 0.2,
    "weight_mtl_num_barlines": 0.2,
    "weight_mtl_tempo": 0.3,
    "weight_mtl_meter": 0.4,
    "weight_mtl_num_rests": 0.0,
}

_MTL_ZERO_WEIGHTS = {k: 0.0 for k in _MTL_DEFAULT_WEIGHTS}

# Symmetric tasks: shared concept seen by both audio + score
_MTL_SYMMETRIC_TASKS = {
    "weight_mtl_key", "weight_mtl_register", "weight_mtl_polyphony",
    "weight_mtl_density", "weight_mtl_num_notes", "weight_mtl_num_barlines",
}

# Asymmetric tasks: specialist encoders (audio=tempo, score=meter)
_MTL_ASYMMETRIC_TASKS = {"weight_mtl_tempo", "weight_mtl_meter"}


def create_mtl_profile(variant: str) -> Dict[str, Any]:
    """
    Returns MTL weight overrides for a given ablation variant.

    Variants:
        "full"             – All MTL tasks at default weights (current baseline)
        "none"             – All MTL weights = 0.0 (pure DCL, no auxiliary tasks)
        "symmetric_only"   – Only symmetric tasks (key/register/polyphony/density/num_notes/num_barlines)
        "asymmetric_only"  – Only asymmetric tasks (tempo from audio, meter from score)
    """
    if variant == "full":
        return dict(_MTL_DEFAULT_WEIGHTS)

    elif variant == "none":
        return dict(_MTL_ZERO_WEIGHTS)

    elif variant == "symmetric_only":
        weights = dict(_MTL_ZERO_WEIGHTS)
        for task in _MTL_SYMMETRIC_TASKS:
            weights[task] = _MTL_DEFAULT_WEIGHTS[task]
        return weights

    elif variant == "asymmetric_only":
        weights = dict(_MTL_ZERO_WEIGHTS)
        for task in _MTL_ASYMMETRIC_TASKS:
            weights[task] = _MTL_DEFAULT_WEIGHTS[task]
        return weights

    else:
        raise ValueError(
            f"Unknown MTL variant: '{variant}'. "
            f"Choose from: full, none, symmetric_only, asymmetric_only"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Ablation Registry
# Each entry maps (dimension, variant) → FUSANetConfig field overrides
# ─────────────────────────────────────────────────────────────────────────────
ABLATION_REGISTRY: Dict[tuple, Dict[str, Any]] = {

    # ── Initialization Strategy ───────────────────────────────────────────────
    # Key thesis comparison: CCA warmup vs cold start (same MTL/arch otherwise)
    ("init", "cca"):  {"disable_cca": False, **create_mtl_profile("full")},
    ("init", "cold"): {"disable_cca": True,  **create_mtl_profile("full")},

    # ── MTL Dimension ─────────────────────────────────────────────────────────
    ("mtl", "full"):           {"disable_cca": True, **create_mtl_profile("full")},
    ("mtl", "none"):           {"disable_cca": True, **create_mtl_profile("none")},
    ("mtl", "symmetric_only"): {"disable_cca": True, **create_mtl_profile("symmetric_only")},
    ("mtl", "asymmetric_only"):{"disable_cca": True, **create_mtl_profile("asymmetric_only")},

    # ── Projector Architecture Dimension ──────────────────────────────────────
    ("proj", "residual"): {"disable_cca": True, "projector_type": "residual", **create_mtl_profile("full")},
    ("proj", "linear"):   {"disable_cca": True, "projector_type": "linear",   **create_mtl_profile("full")},
    ("proj", "mlp"):      {"disable_cca": True, "projector_type": "mlp",      **create_mtl_profile("full")},

    # ── Pooling Strategy Dimension ────────────────────────────────────────────
    ("pool", "concat"): {"disable_cca": True, "pooling_type": "concat", **create_mtl_profile("full")},
    ("pool", "gem"):    {"disable_cca": True, "pooling_type": "gem",    **create_mtl_profile("full")},
}


# Human-readable descriptions for each experiment
ABLATION_DESCRIPTIONS: Dict[tuple, str] = {
    ("init", "cca"):            "Baseline: CCA warmup + full MTL (fast convergence prior)",
    ("init", "cold"):           "Ablation: cold start (no CCA) + full MTL",
    ("mtl", "full"):            "MTL baseline: all 8 tasks enabled (cold start)",
    ("mtl", "none"):            "MTL ablation: no auxiliary tasks (pure DCL)",
    ("mtl", "symmetric_only"): "MTL ablation: symmetric tasks only (key/register/poly/density/notes/barlines)",
    ("mtl", "asymmetric_only"):"MTL ablation: asymmetric tasks only (tempo:audio, meter:score)",
    ("proj", "residual"):       "Projector baseline: residual adapter (linear base + MLP correction)",
    ("proj", "linear"):         "Projector ablation: simple linear projection",
    ("proj", "mlp"):            "Projector ablation: pure MLP (4x bottleneck)",
    ("pool", "concat"):         "Pooling baseline: concatenated mean+max",
    ("pool", "gem"):            "Pooling ablation: Generalized Mean Pooling (learnable p)",
}


def build_ablation_config(
    base_config: FUSANetConfig,
    dimension: str,
    variant: str,
) -> FUSANetConfig:
    """
    Builds a FUSANetConfig for a given ablation experiment.

    Applies in order:
        1. Mandatory overrides (epochs=400, seed=42, frozen encoders, ...)
        2. Variant-specific overrides from ABLATION_REGISTRY
           (variant overrides WIN over mandatory — allows init/cca to enable CCA)

    Args:
        base_config: Starting FUSANetConfig (paths, batch size, etc. already set)
        dimension:   Ablation dimension: "init", "mtl", "proj", or "pool"
        variant:     Variant name within that dimension

    Returns:
        FUSANetConfig with all overrides applied
    """
    key = (dimension, variant)
    if key not in ABLATION_REGISTRY:
        available = list_experiments()
        raise ValueError(
            f"Unknown ablation experiment ({dimension!r}, {variant!r}).\n"
            f"Available experiments:\n{available}"
        )

    # Mandatory first, then variant-specific WINS (allows CCA override)
    overrides = {
        **MANDATORY_ABLATION_OVERRIDES,
        **ABLATION_REGISTRY[key],
    }

    config = replace(base_config, **overrides)
    return config


def list_experiments() -> str:
    """Returns a formatted table of all available ablation experiments."""
    lines = [
        f"{'Dimension':<12} {'Variant':<20} Description",
        "─" * 80,
    ]
    for (dim, var), desc in ABLATION_DESCRIPTIONS.items():
        lines.append(f"{dim:<12} {var:<20} {desc}")
    return "\n".join(lines)
