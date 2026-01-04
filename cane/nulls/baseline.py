"""
N0: Baseline Null Model

Plain baseline ensemble with no matching. This is the unconstrained
reference against which effects are measured.
"""

import numpy as np

from .base import NullModel


class BaselineNull(NullModel):
    """
    N0: Baseline null - no matching applied.

    Simply returns the original baseline samples unchanged.
    This represents the unconstrained distribution.
    """

    name = "N0"
    description = "Plain baseline ensemble (no matching)"
    applicable_families = ["vector", "matrix"]

    def generate(
        self,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
        family: str,
    ) -> np.ndarray:
        """
        Return baseline samples unchanged.

        The N0 null is the raw baseline - effects computed against
        this show the full distributional shift from constraints.
        """
        return baseline_samples.copy()
