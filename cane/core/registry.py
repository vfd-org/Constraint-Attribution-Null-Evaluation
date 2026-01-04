"""
Registry for constraints, null models, and metrics.

Provides centralized access to all components used in CANE experiments.
"""

from typing import Callable, Dict, List, Optional
import numpy as np


class ConstraintRegistry:
    """Registry for constraint energy functions."""

    _constraints: Dict[str, Callable] = {}

    @classmethod
    def register(cls, name: str, fn: Callable) -> None:
        """Register a constraint function."""
        cls._constraints[name] = fn

    @classmethod
    def get(cls, name: str) -> Callable:
        """Get a constraint function by name."""
        if name not in cls._constraints:
            raise ValueError(f"Unknown constraint: {name}")
        return cls._constraints[name]

    @classmethod
    def list_constraints(cls) -> List[str]:
        """List all registered constraints."""
        return list(cls._constraints.keys())

    @classmethod
    def compute_energy(
        cls, samples: np.ndarray, constraints: List[str], family: str = "vector"
    ) -> np.ndarray:
        """
        Compute total energy for samples under given constraints.

        Args:
            samples: Array of shape (n_samples, ...) - vectors or matrices
            constraints: List of constraint names to apply
            family: 'vector' or 'matrix'

        Returns:
            Array of shape (n_samples,) with total energy per sample
        """
        n_samples = samples.shape[0]
        total_energy = np.zeros(n_samples)

        for constraint_name in constraints:
            fn = cls.get(constraint_name)
            energy = fn(samples, family=family)
            total_energy += energy

        return total_energy


class NullRegistry:
    """Registry for null model generators."""

    _nulls: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, null_class: type) -> None:
        """Register a null model class."""
        cls._nulls[name] = null_class

    @classmethod
    def get(cls, name: str) -> type:
        """Get a null model class by name."""
        if name not in cls._nulls:
            raise ValueError(f"Unknown null model: {name}")
        return cls._nulls[name]

    @classmethod
    def list_nulls(cls) -> List[str]:
        """List all registered null models."""
        return list(cls._nulls.keys())


class MetricRegistry:
    """Registry for metric computation functions."""

    _metrics: Dict[str, Callable] = {}

    @classmethod
    def register(cls, name: str, fn: Callable) -> None:
        """Register a metric function."""
        cls._metrics[name] = fn

    @classmethod
    def get(cls, name: str) -> Callable:
        """Get a metric function by name."""
        if name not in cls._metrics:
            raise ValueError(f"Unknown metric: {name}")
        return cls._metrics[name]

    @classmethod
    def list_metrics(cls) -> List[str]:
        """List all registered metrics."""
        return list(cls._metrics.keys())


# ============================================================================
# Built-in Constraint Functions
# ============================================================================


def smoothness_energy(samples: np.ndarray, family: str = "vector") -> np.ndarray:
    """
    Smoothness constraint: penalizes differences between adjacent elements.

    For vectors: sum of squared differences between adjacent elements.
    For matrices: applied to flattened form.
    """
    if family == "matrix":
        # Flatten matrices for smoothness computation
        n_samples = samples.shape[0]
        flat = samples.reshape(n_samples, -1)
    else:
        flat = samples

    # Compute squared differences between adjacent elements
    diffs = np.diff(flat, axis=1)
    energy = np.sum(diffs**2, axis=1)
    return energy


def l1_energy(samples: np.ndarray, family: str = "vector") -> np.ndarray:
    """
    L1 sparsity constraint: penalizes sum of absolute values.

    Encourages sparse representations.
    """
    if family == "matrix":
        n_samples = samples.shape[0]
        flat = samples.reshape(n_samples, -1)
    else:
        flat = samples

    energy = np.sum(np.abs(flat), axis=1)
    return energy


def hierarchy_energy(samples: np.ndarray, family: str = "vector") -> np.ndarray:
    """
    Hierarchy constraint: penalizes deviation from monotonic decay.

    Encourages larger values at the start, smaller at the end.
    """
    if family == "matrix":
        n_samples = samples.shape[0]
        flat = samples.reshape(n_samples, -1)
    else:
        flat = samples

    # Sort absolute values in descending order per sample
    abs_vals = np.abs(flat)

    # Compute how much the actual values deviate from sorted order
    sorted_vals = np.sort(abs_vals, axis=1)[:, ::-1]
    energy = np.sum((abs_vals - sorted_vals) ** 2, axis=1)

    return energy


def lowrank_energy(samples: np.ndarray, family: str = "matrix") -> np.ndarray:
    """
    Low-rank constraint: penalizes nuclear norm (sum of singular values).

    Encourages low-rank structure in matrices.
    """
    if family != "matrix":
        raise ValueError("lowrank constraint only applies to matrices")

    n_samples = samples.shape[0]
    energy = np.zeros(n_samples)

    for i in range(n_samples):
        # Compute singular values
        s = np.linalg.svd(samples[i], compute_uv=False)
        # Nuclear norm as energy
        energy[i] = np.sum(s)

    return energy


# Register built-in constraints
ConstraintRegistry.register("smoothness", smoothness_energy)
ConstraintRegistry.register("l1", l1_energy)
ConstraintRegistry.register("hierarchy", hierarchy_energy)
ConstraintRegistry.register("lowrank", lowrank_energy)
