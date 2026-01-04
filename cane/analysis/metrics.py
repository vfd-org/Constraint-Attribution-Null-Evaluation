"""
Metric Computation for CANE

Computes structural metrics on samples to quantify distributional effects.
Metrics are computed with optional importance weights for reweighted ensembles.
"""

from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from ..config import CANEConfig


class MetricComputer:
    """
    Computes structural metrics on samples.

    Metrics include:
    - PCA-based: n90 (components for 90% variance), AUC, intrinsic dimension
    - Sparsity: Gini coefficient
    - Clustering: silhouette score
    - Matrix-specific: rank proxy, condition number
    """

    def __init__(self, config: CANEConfig):
        self.config = config

    def compute_all(
        self,
        samples: np.ndarray,
        weights: Optional[np.ndarray] = None,
        family: str = "vector",
    ) -> Dict[str, float]:
        """
        Compute all applicable metrics for samples.

        Args:
            samples: Array of shape (n_samples, ...) - vectors or matrices
            weights: Optional importance weights (n_samples,)
            family: "vector" or "matrix"

        Returns:
            Dictionary of metric_name -> value
        """
        metrics = {}

        # Flatten matrices for metrics that work on flat arrays
        if family == "matrix":
            n_samples = samples.shape[0]
            flat_samples = samples.reshape(n_samples, -1)
        else:
            flat_samples = samples

        # Core metrics (both families)
        pca_metrics = self._compute_pca_metrics(flat_samples, weights)
        metrics.update(pca_metrics)

        gini = self._compute_gini(flat_samples, weights)
        metrics["gini"] = gini

        clustering = self._compute_clustering_tendency(flat_samples, weights)
        metrics["silhouette"] = clustering

        # Matrix-specific metrics
        if family == "matrix":
            matrix_metrics = self._compute_matrix_metrics(samples, weights)
            metrics.update(matrix_metrics)

        return metrics

    def _compute_pca_metrics(
        self, samples: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute PCA-based metrics.

        Returns:
            - n90: Number of components to reach 90% variance
            - pca_auc: Area under explained variance curve (normalized)
            - intrinsic_dim: Participation ratio of eigenvalues
        """
        n_samples, n_features = samples.shape

        # Compute weighted covariance if weights provided
        if weights is not None:
            # Center using weighted mean
            weighted_mean = np.average(samples, axis=0, weights=weights)
            centered = samples - weighted_mean

            # Vectorized weighted covariance: (centered.T * weights) @ centered
            weighted_centered = centered * weights[:, np.newaxis]
            cov = weighted_centered.T @ centered
        else:
            # Standard covariance
            cov = np.cov(samples, rowvar=False)

        # Compute eigenvalues
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order
        eigenvalues = np.maximum(eigenvalues, 0)  # Numerical stability

        # Explained variance ratio
        total_var = np.sum(eigenvalues)
        if total_var > 0:
            explained_ratio = eigenvalues / total_var
            cumulative = np.cumsum(explained_ratio)
        else:
            explained_ratio = np.ones(len(eigenvalues)) / len(eigenvalues)
            cumulative = np.cumsum(explained_ratio)

        # n90: components for 90% variance
        n90 = np.searchsorted(cumulative, 0.9) + 1
        n90 = min(n90, len(eigenvalues))

        # AUC: area under explained variance curve (normalized)
        n_components = len(explained_ratio)
        pca_auc = np.trapz(cumulative) / n_components

        # Intrinsic dimension: participation ratio
        if np.sum(eigenvalues**2) > 0:
            intrinsic_dim = (np.sum(eigenvalues) ** 2) / np.sum(eigenvalues**2)
        else:
            intrinsic_dim = 1.0

        return {
            "n90": float(n90),
            "pca_auc": float(pca_auc),
            "intrinsic_dim": float(intrinsic_dim),
        }

    def _compute_gini(
        self, samples: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> float:
        """
        Compute Gini coefficient of absolute values.

        Measures inequality/sparsity. Values close to 1 indicate sparse.
        """
        # Take absolute values and flatten
        abs_vals = np.abs(samples).flatten()

        if len(abs_vals) == 0:
            return 0.0

        # Sort values
        sorted_vals = np.sort(abs_vals)
        n = len(sorted_vals)

        # Compute Gini using the formula: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
        index = np.arange(1, n + 1)
        total = np.sum(sorted_vals)

        if total == 0:
            return 0.0

        gini = (2 * np.sum(index * sorted_vals)) / (n * total) - (n + 1) / n

        return float(np.clip(gini, 0, 1))

    def _compute_clustering_tendency(
        self, samples: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> float:
        """
        Compute clustering tendency using silhouette score.

        Tests k=2..6 and returns best silhouette score.
        """
        n_samples = samples.shape[0]

        # Need at least k+1 samples for k clusters
        if n_samples < self.config.cluster_k_max + 1:
            return 0.0

        # Subsample if too many samples (for speed)
        max_samples = 500
        if n_samples > max_samples:
            if weights is not None:
                # Weighted resampling
                indices = np.random.choice(
                    n_samples, size=max_samples, replace=False, p=weights
                )
            else:
                indices = np.random.choice(n_samples, size=max_samples, replace=False)
            samples = samples[indices]

        # Reduce dimensionality for clustering
        n_components = min(10, samples.shape[1], n_samples - 1)
        if n_components < 2:
            return 0.0

        pca = PCA(n_components=n_components)
        try:
            reduced = pca.fit_transform(samples)
        except Exception:
            return 0.0

        # Try different k values
        best_score = -1.0

        for k in range(self.config.cluster_k_min, self.config.cluster_k_max + 1):
            if k >= len(reduced):
                continue

            try:
                kmeans = KMeans(n_clusters=k, random_state=self.config.seed, n_init=1, max_iter=100)
                labels = kmeans.fit_predict(reduced)

                # Check we have at least 2 unique labels
                if len(np.unique(labels)) < 2:
                    continue

                score = silhouette_score(reduced, labels)
                best_score = max(best_score, score)
            except Exception:
                continue

        return float(best_score) if best_score > -1 else 0.0

    def _compute_matrix_metrics(
        self, matrices: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute matrix-specific metrics.

        Returns:
            - rank_proxy: Number of singular values above threshold
            - condition_number: σ1 / σk
        """
        n_samples = matrices.shape[0]

        rank_proxies = []
        condition_numbers = []

        for i in range(n_samples):
            M = matrices[i]
            s = np.linalg.svd(M, compute_uv=False)

            # Rank proxy: count σ > threshold
            threshold = self.config.rank_threshold_factor * s[0] if s[0] > 0 else 1e-10
            rank_proxy = np.sum(s > threshold)
            rank_proxies.append(rank_proxy)

            # Condition number: σ1 / σk (avoid division by zero)
            if s[-1] > 1e-10:
                cond = s[0] / s[-1]
            else:
                cond = s[0] / 1e-10
            condition_numbers.append(cond)

        # Compute weighted averages
        if weights is not None:
            avg_rank = np.average(rank_proxies, weights=weights)
            avg_cond = np.average(condition_numbers, weights=weights)
        else:
            avg_rank = np.mean(rank_proxies)
            avg_cond = np.mean(condition_numbers)

        return {
            "rank_proxy": float(avg_rank),
            "condition_number": float(avg_cond),
        }


def get_metric_names(family: str = "vector") -> List[str]:
    """Return list of metric names for a family."""
    base_metrics = ["n90", "pca_auc", "intrinsic_dim", "gini", "silhouette"]

    if family == "matrix":
        return base_metrics + ["rank_proxy", "condition_number"]

    return base_metrics
