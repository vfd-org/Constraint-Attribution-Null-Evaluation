"""
N2: Spectrum-Matched Null Model (Matrices Only)

Matches the singular value spectrum distribution of constrained matrices.
This controls for effects that arise simply from spectral properties
rather than structural matrix features.
"""

import numpy as np
from scipy.spatial.distance import cdist

from .base import NullModel


class SpectrumMatchedNull(NullModel):
    """
    N2: Spectrum-matched baseline (matrices only).

    Creates a subset of baseline matrices that matches the singular value
    spectrum distribution of constrained matrices. This controls for
    effects arising from spectral structure.

    Method:
    1. Compute singular values for all baseline matrices
    2. Compute target spectrum from low-energy (constrained) matrices
    3. Use nearest-neighbor matching on (σ1, σ2, σ3, ||M||_F)
    4. Select matched subset
    """

    name = "N2"
    description = "Spectrum-matched baseline (matrices only)"
    applicable_families = ["matrix"]

    def generate(
        self,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
        family: str,
    ) -> np.ndarray:
        """
        Generate spectrum-matched null samples for matrices.

        Uses nearest-neighbor matching on spectral features.
        """
        if family != "matrix":
            raise ValueError("N2 (spectrum-matched) only applies to matrices")

        n_samples = baseline_samples.shape[0]

        # Compute spectral features for all samples
        spectral_features = self._compute_spectral_features(baseline_samples)

        # Use energy to determine target distribution
        # Low energy samples define the target
        energy_ranks = np.argsort(constrained_energies)
        n_target = n_samples // 4  # Use bottom 25% as targets

        target_indices = energy_ranks[:n_target]
        target_features = spectral_features[target_indices]

        # For each baseline sample, find nearest target
        # Use all baseline samples as candidates
        distances = cdist(spectral_features, target_features, metric="euclidean")
        nearest_target = np.argmin(distances, axis=1)

        # Compute distance to nearest target
        min_distances = distances[np.arange(n_samples), nearest_target]

        # Weight by inverse distance (samples closer to targets are preferred)
        weights = 1.0 / (1.0 + min_distances)
        weights = weights / np.sum(weights)

        # Sample with replacement according to weights
        matched_indices = np.random.choice(
            n_samples, size=n_samples, replace=True, p=weights
        )

        return baseline_samples[matched_indices]

    def _compute_spectral_features(self, matrices: np.ndarray) -> np.ndarray:
        """
        Compute spectral feature vector for each matrix.

        Features: [σ1, σ2, σ3, ||M||_F] (top-3 singular values + Frobenius norm)
        """
        n_samples = matrices.shape[0]
        n_features = 4  # σ1, σ2, σ3, Frobenius norm

        features = np.zeros((n_samples, n_features))

        for i in range(n_samples):
            M = matrices[i]

            # Compute singular values
            s = np.linalg.svd(M, compute_uv=False)

            # Top-3 singular values (pad with zeros if fewer)
            n_sv = min(3, len(s))
            features[i, :n_sv] = s[:n_sv]

            # Frobenius norm
            features[i, 3] = np.linalg.norm(M, "fro")

        # Normalize features for distance computation
        feature_stds = np.std(features, axis=0)
        feature_stds[feature_stds == 0] = 1.0
        features = features / feature_stds

        return features
