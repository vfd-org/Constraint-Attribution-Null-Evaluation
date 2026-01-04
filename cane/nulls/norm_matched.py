"""
N1: Norm-Matched Null Model

Produces a baseline subset matched to the constrained sample norm distribution.
This controls for the possibility that effects are driven by sample norms
rather than structural features.
"""

import numpy as np

from .base import NullModel


class NormMatchedNull(NullModel):
    """
    N1: Norm-matched baseline.

    Creates a subset of baseline samples that matches the norm distribution
    of the reweighted (constrained) samples. This controls for trivial
    effects that arise simply from selecting samples with particular norms.

    Method:
    1. Compute norms of baseline samples
    2. Compute target norm distribution from constrained samples (using energies as proxy)
    3. Bin norms into ~20 bins
    4. Subsample baseline to match target distribution
    """

    name = "N1"
    description = "Norm-matched baseline subset"
    applicable_families = ["vector", "matrix"]

    def generate(
        self,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
        family: str,
    ) -> np.ndarray:
        """
        Generate norm-matched null samples.

        Uses binning to match the norm distribution of low-energy
        (likely to be selected under constraints) samples.
        """
        n_samples = baseline_samples.shape[0]
        n_bins = self.config.norm_bins

        # Compute norms
        if family == "matrix":
            # Frobenius norm for matrices
            norms = np.linalg.norm(
                baseline_samples.reshape(n_samples, -1), axis=1
            )
        else:
            # L2 norm for vectors
            norms = np.linalg.norm(baseline_samples, axis=1)

        # Use energy as a proxy for which samples would be selected
        # Low energy samples are more likely under constraints
        # Create target weights based on inverse energy ranking
        energy_ranks = np.argsort(np.argsort(constrained_energies))
        target_weights = 1.0 / (1.0 + energy_ranks / n_samples)
        target_weights = target_weights / np.sum(target_weights)

        # Bin the norms
        norm_min, norm_max = np.min(norms), np.max(norms)
        bin_edges = np.linspace(norm_min, norm_max, n_bins + 1)
        bin_indices = np.digitize(norms, bin_edges[:-1]) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        # Compute target bin counts from weighted samples
        target_bin_counts = np.zeros(n_bins)
        for i in range(n_samples):
            target_bin_counts[bin_indices[i]] += target_weights[i]

        # Normalize to get target proportions
        target_bin_counts = target_bin_counts / np.sum(target_bin_counts)
        target_counts = (target_bin_counts * n_samples).astype(int)

        # Ensure we have at least some samples
        target_counts = np.maximum(target_counts, 1)

        # Sample from each bin to match target distribution
        matched_indices = []
        for b in range(n_bins):
            bin_mask = bin_indices == b
            bin_samples = np.where(bin_mask)[0]

            if len(bin_samples) > 0:
                n_to_sample = min(target_counts[b], len(bin_samples))
                if n_to_sample > 0:
                    sampled = np.random.choice(
                        bin_samples, size=n_to_sample, replace=False
                    )
                    matched_indices.extend(sampled)

        # If we have fewer samples than original, pad by resampling
        matched_indices = np.array(matched_indices)
        if len(matched_indices) < n_samples:
            extra_needed = n_samples - len(matched_indices)
            extra_indices = np.random.choice(
                matched_indices, size=extra_needed, replace=True
            )
            matched_indices = np.concatenate([matched_indices, extra_indices])

        # Shuffle to remove bin ordering
        np.random.shuffle(matched_indices)

        return baseline_samples[matched_indices[:n_samples]]
