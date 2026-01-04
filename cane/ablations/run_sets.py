"""
Ablation Set Execution

Runs ablation experiments across constraint sets, betas, and null models.
"""

from typing import Dict, List, Tuple

import numpy as np

from ..config import CANEConfig
from ..core.registry import ConstraintRegistry
from ..nulls import get_null_model
from ..analysis.metrics import MetricComputer
from .enumerate_sets import get_constraint_set_key


class AblationRunner:
    """
    Executes ablation experiments for a parameter family.

    For each constraint set:
    - Generate baseline samples
    - Compute constraint energies
    - Apply Boltzmann reweighting at each beta
    - Compute metrics on reweighted samples
    - Repeat for each null model
    """

    def __init__(self, config: CANEConfig, verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.metric_computer = MetricComputer(config)

    def log(self, message: str) -> None:
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(f"  [Ablation] {message}")

    def run_family(
        self,
        family: str,
        constraint_sets: List[Tuple[str, ...]],
        nulls: List[str],
    ) -> Dict:
        """
        Run ablations for a parameter family (vector or matrix).

        Args:
            family: "vector" or "matrix"
            constraint_sets: List of constraint set tuples
            nulls: List of null model names (e.g., ["N0", "N1", "N3"])

        Returns:
            Dictionary with all ablation results
        """
        results = {
            "family": family,
            "constraint_sets": [get_constraint_set_key(cs) for cs in constraint_sets],
            "nulls": nulls,
            "betas": self.config.betas,
            "baseline_dists": self.config.baseline_dists,
            "runs": [],
        }

        for baseline_dist in self.config.baseline_dists:
            self.log(f"Baseline distribution: {baseline_dist}")

            # Generate baseline samples
            baseline_samples = self._generate_baseline(family, baseline_dist)

            for constraint_set in constraint_sets:
                cs_key = get_constraint_set_key(constraint_set)
                self.log(f"  Constraint set: {cs_key}")

                # Compute energies for this constraint set
                energies = ConstraintRegistry.compute_energy(
                    baseline_samples, list(constraint_set), family=family
                )

                for null_name in nulls:
                    # Get null model baseline
                    null_baseline = self._get_null_baseline(
                        null_name, family, baseline_samples, energies
                    )

                    if null_baseline is None:
                        continue

                    for beta in self.config.betas:
                        # Compute weights for constrained samples
                        weights = self._compute_weights(energies, beta)
                        ess = self._compute_ess(weights)

                        # Compute null baseline energies and weights
                        null_energies = ConstraintRegistry.compute_energy(
                            null_baseline, list(constraint_set), family=family
                        )
                        null_weights = self._compute_weights(null_energies, beta)
                        null_ess = self._compute_ess(null_weights)

                        # Compute metrics for both
                        constrained_metrics = self.metric_computer.compute_all(
                            baseline_samples, weights, family=family
                        )
                        null_metrics = self.metric_computer.compute_all(
                            null_baseline, null_weights, family=family
                        )

                        # Store run result
                        run = {
                            "baseline_dist": baseline_dist,
                            "constraint_set": cs_key,
                            "null": null_name,
                            "beta": beta,
                            "ess": float(ess),
                            "null_ess": float(null_ess),
                            "constrained_metrics": constrained_metrics,
                            "null_metrics": null_metrics,
                            "mean_energy": float(np.mean(energies)),
                            "std_energy": float(np.std(energies)),
                        }
                        results["runs"].append(run)

        return results

    def _generate_baseline(self, family: str, dist: str) -> np.ndarray:
        """Generate baseline samples for a family and distribution."""
        n = self.config.n_samples

        if family == "vector":
            d = self.config.vector_dim
            if dist == "gaussian":
                return np.random.randn(n, d)
            elif dist == "uniform":
                return np.random.uniform(-1, 1, size=(n, d))
            else:
                raise ValueError(f"Unknown distribution: {dist}")

        elif family == "matrix":
            k = self.config.matrix_dim
            if dist == "gaussian":
                return np.random.randn(n, k, k)
            elif dist == "uniform":
                return np.random.uniform(-1, 1, size=(n, k, k))
            else:
                raise ValueError(f"Unknown distribution: {dist}")

        else:
            raise ValueError(f"Unknown family: {family}")

    def _get_null_baseline(
        self,
        null_name: str,
        family: str,
        baseline_samples: np.ndarray,
        constrained_energies: np.ndarray,
    ) -> np.ndarray:
        """
        Get null model baseline samples.

        Some null models transform/filter the baseline samples.
        """
        NullClass = get_null_model(null_name)
        null_model = NullClass(self.config)

        # Check if this null is applicable to this family
        if not null_model.applies_to(family):
            return None

        return null_model.generate(baseline_samples, constrained_energies, family)

    def _compute_weights(self, energies: np.ndarray, beta: float) -> np.ndarray:
        """
        Compute Boltzmann weights: w = exp(-beta * E).

        Normalizes weights to sum to 1.
        """
        if beta == 0:
            # Uniform weights
            n = len(energies)
            return np.ones(n) / n

        # Shift for numerical stability
        log_weights = -beta * energies
        log_weights = log_weights - np.max(log_weights)
        weights = np.exp(log_weights)
        weights = weights / np.sum(weights)

        return weights

    def _compute_ess(self, weights: np.ndarray) -> float:
        """
        Compute Effective Sample Size (ESS).

        ESS = 1 / sum(w_i^2) for normalized weights
        """
        return 1.0 / np.sum(weights**2)
