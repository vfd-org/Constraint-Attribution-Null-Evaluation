"""
Base class for null models.
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from ..config import CANEConfig


class NullModel(ABC):
    """
    Abstract base class for null models.

    Null models provide controlled baselines for evaluating whether
    observed effects are non-trivial. Each null preserves certain
    properties while breaking others.
    """

    name: str = "base"
    description: str = "Base null model"

    # Which families this null applies to
    applicable_families: List[str] = ["vector", "matrix"]

    def __init__(self, config: CANEConfig):
        self.config = config

    def applies_to(self, family: str) -> bool:
        """Check if this null model applies to the given family."""
        return family in self.applicable_families

    @abstractmethod
    def generate(
        self,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
        family: str,
    ) -> np.ndarray:
        """
        Generate null model samples.

        Args:
            baseline_samples: Original baseline samples (n_samples, ...)
            constrained_energies: Energies of baseline under constraints
            family: "vector" or "matrix"

        Returns:
            Null model samples with same shape as baseline_samples
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
