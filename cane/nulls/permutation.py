"""
N3: Permutation Null Model (Vectors Only)

Permutes coordinates of each baseline sample to destroy adjacency effects
while preserving the marginal distribution.
"""

import numpy as np

from .base import NullModel


class PermutationNull(NullModel):
    """
    N3: Permutation null (vectors only).

    Randomly permutes the coordinates of each vector sample.
    This destroys any adjacency/smoothness structure while preserving:
    - The marginal distribution of each sample
    - L1 and L2 norms
    - Overall distributional properties

    This controls for effects that depend on coordinate ordering,
    such as smoothness constraints.
    """

    name = "N3"
    description = "Permutation null (vectors only)"
    applicable_families = ["vector"]

    def generate(
        self,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
        family: str,
    ) -> np.ndarray:
        """
        Generate permutation null samples.

        Each sample's coordinates are randomly permuted using
        a fixed seed per run for reproducibility.
        """
        if family != "vector":
            raise ValueError("N3 (permutation) only applies to vectors")

        n_samples, n_dims = baseline_samples.shape

        # Create permuted samples
        permuted = np.zeros_like(baseline_samples)

        # Use deterministic permutations based on config seed
        # Each sample gets a different permutation, but reproducible
        rng = np.random.RandomState(self.config.seed + 12345)

        for i in range(n_samples):
            perm = rng.permutation(n_dims)
            permuted[i] = baseline_samples[i, perm]

        return permuted
