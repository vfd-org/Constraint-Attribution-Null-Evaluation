"""
Effect Size Computation for CANE

Computes effect sizes comparing constrained vs null distributions.
"""

from typing import Dict, List

import numpy as np

from ..config import CANEConfig
from .metrics import get_metric_names


class EffectAnalyzer:
    """
    Computes effect sizes for all ablation runs.

    Effect size is defined as:
        Δ = metric_constrained - metric_null

    For each combination of:
    - Constraint set
    - Beta value
    - Null model
    - Metric
    """

    def __init__(self, config: CANEConfig):
        self.config = config

    def compute_all_effects(
        self, vector_results: Dict, matrix_results: Dict
    ) -> Dict:
        """
        Compute effect sizes for all runs.

        Returns:
            Dictionary with:
            - rows: List of effect records (for CSV)
            - summary: Aggregated summary statistics
        """
        rows = []

        # Process vector results
        if vector_results and "runs" in vector_results:
            vector_rows = self._process_family_results(vector_results, "vector")
            rows.extend(vector_rows)

        # Process matrix results
        if matrix_results and "runs" in matrix_results:
            matrix_rows = self._process_family_results(matrix_results, "matrix")
            rows.extend(matrix_rows)

        # Compute summary statistics
        summary = self._compute_summary(rows)

        return {"rows": rows, "summary": summary}

    def _process_family_results(self, results: Dict, family: str) -> List[Dict]:
        """Process results for one family (vector or matrix)."""
        rows = []
        metric_names = get_metric_names(family)

        for run in results["runs"]:
            constrained_metrics = run["constrained_metrics"]
            null_metrics = run["null_metrics"]

            for metric_name in metric_names:
                if metric_name not in constrained_metrics:
                    continue
                if metric_name not in null_metrics:
                    continue

                constrained_val = constrained_metrics[metric_name]
                null_val = null_metrics[metric_name]
                effect_delta = constrained_val - null_val

                row = {
                    "family": family,
                    "baseline_dist": run["baseline_dist"],
                    "null": run["null"],
                    "beta": run["beta"],
                    "constraint_set": run["constraint_set"],
                    "metric_name": metric_name,
                    "metric_baseline": null_val,
                    "metric_constrained": constrained_val,
                    "effect_delta": effect_delta,
                    "ess": run["ess"],
                }
                rows.append(row)

        return rows

    def _compute_summary(self, rows: List[Dict]) -> Dict:
        """Compute summary statistics across all runs."""
        if not rows:
            return {}

        # Group by constraint_set and metric
        grouped = {}
        for row in rows:
            key = (row["family"], row["constraint_set"], row["metric_name"])
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(row["effect_delta"])

        # Compute stats per group
        summary = {}
        for key, deltas in grouped.items():
            family, constraint_set, metric_name = key
            if family not in summary:
                summary[family] = {}
            if constraint_set not in summary[family]:
                summary[family][constraint_set] = {}

            summary[family][constraint_set][metric_name] = {
                "mean_delta": float(np.mean(deltas)),
                "std_delta": float(np.std(deltas)),
                "min_delta": float(np.min(deltas)),
                "max_delta": float(np.max(deltas)),
                "n_observations": len(deltas),
            }

        return summary

    def get_effects_at_beta(
        self, effects_data: Dict, beta: float, null: str = "N0"
    ) -> Dict:
        """
        Get effects at a specific beta and null.

        Useful for attribution analysis at a fixed operating point.
        """
        rows = effects_data["rows"]
        filtered = {}

        for row in rows:
            if row["beta"] != beta or row["null"] != null:
                continue

            key = (row["family"], row["constraint_set"], row["metric_name"])
            filtered[key] = row["effect_delta"]

        return filtered

    def get_effects_by_null(
        self, effects_data: Dict, constraint_set: str, metric_name: str
    ) -> Dict[str, List[float]]:
        """
        Get effects for a constraint set across null models.

        Returns dict mapping null -> list of effect deltas (across betas).
        """
        rows = effects_data["rows"]
        by_null = {}

        for row in rows:
            if row["constraint_set"] != constraint_set:
                continue
            if row["metric_name"] != metric_name:
                continue

            null = row["null"]
            if null not in by_null:
                by_null[null] = []
            by_null[null].append(row["effect_delta"])

        return by_null
