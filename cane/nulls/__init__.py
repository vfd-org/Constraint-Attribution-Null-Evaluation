"""
CANE Null Models Module

Implements the null hierarchy for control comparisons:
- N0: Baseline (no matching)
- N1: Norm-matched baseline
- N2: Spectrum-matched baseline (matrices only)
- N3: Permutation null (vectors only)
"""

from .base import NullModel
from .baseline import BaselineNull
from .norm_matched import NormMatchedNull
from .spectrum_matched import SpectrumMatchedNull
from .permutation import PermutationNull

# Registry of null models
NULL_MODELS = {
    "N0": BaselineNull,
    "N1": NormMatchedNull,
    "N2": SpectrumMatchedNull,
    "N3": PermutationNull,
}


def get_null_model(name: str) -> type:
    """Get a null model class by name."""
    if name not in NULL_MODELS:
        raise ValueError(
            f"Unknown null model: {name}. Available: {list(NULL_MODELS.keys())}"
        )
    return NULL_MODELS[name]


def list_null_models() -> list:
    """List all available null model names."""
    return list(NULL_MODELS.keys())


__all__ = [
    "NullModel",
    "BaselineNull",
    "NormMatchedNull",
    "SpectrumMatchedNull",
    "PermutationNull",
    "get_null_model",
    "list_null_models",
]
