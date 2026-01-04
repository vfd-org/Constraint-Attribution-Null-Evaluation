"""
Attribution and Synergy Analysis for CANE

Computes main effects and pairwise interactions (ANOVA-style).
"""

from typing import Dict, List, Tuple

import numpy as np

from ..config import CANEConfig
from ..ablations.enumerate_sets import (
    get_single_constraints,
    get_pair_constraints,
    get_constraint_set_key,
)


class AttributionAnalyzer:
    """
    Computes constraint attribution and synergy.

    Main effect for constraint A:
        effect(A) = Δ(metric | A)

    Pairwise synergy for A+B:
        synergy(A,B) = Δ(metric | A+B) - Δ(metric | A) - Δ(metric | B)

    Positive synergy indicates super-additive interaction.
    Negative synergy indicates redundancy.
    """

    def __init__(self, config: CANEConfig):
        self.config = config

    def compute_attribution(self, effects_data: Dict) -> Dict:
        """
        Compute full attribution analysis.

        Returns:
            Dictionary with:
            - main_effects: Main effect table per constraint
            - synergy: Pairwise synergy table
            - ranking: Constraints ranked by effect size per metric
            - note: Disclaimer about interpretation
        """
        rows = effects_data["rows"]

        # Separate by family
        vector_rows = [r for r in rows if r["family"] == "vector"]
        matrix_rows = [r for r in rows if r["family"] == "matrix"]

        result = {
            "vector": self._compute_family_attribution(vector_rows, "vector"),
            "matrix": self._compute_family_attribution(matrix_rows, "matrix"),
            "note": (
                "Attribution is descriptive, not causal. "
                "Effects describe distributional shifts under constraints. "
                "Synergy values indicate deviation from additive combination."
            ),
        }

        return result

    def _compute_family_attribution(self, rows: List[Dict], family: str) -> Dict:
        """Compute attribution for one family."""
        if not rows:
            return {"main_effects": {}, "synergy": {}, "ranking": {}}

        # Get constraint set keys
        constraint_sets = list(set(r["constraint_set"] for r in rows))
        single_constraints = [cs for cs in constraint_sets if "+" not in cs]
        pair_constraints = [cs for cs in constraint_sets if cs.count("+") == 1]

        # Get metric names
        metric_names = list(set(r["metric_name"] for r in rows))

        # Get nulls
        nulls = list(set(r["null"] for r in rows))

        # Index effects by (null, beta, constraint_set, metric)
        effects_index = {}
        for row in rows:
            key = (row["null"], row["beta"], row["constraint_set"], row["metric_name"])
            effects_index[key] = row["effect_delta"]

        # Compute main effects (averaged over betas)
        main_effects = self._compute_main_effects(
            effects_index, single_constraints, metric_names, nulls
        )

        # Compute synergy (averaged over betas)
        synergy = self._compute_synergy(
            effects_index, single_constraints, pair_constraints, metric_names, nulls
        )

        # Compute ranking
        ranking = self._compute_ranking(main_effects, metric_names, nulls)

        return {
            "main_effects": main_effects,
            "synergy": synergy,
            "ranking": ranking,
        }

    def _compute_main_effects(
        self,
        effects_index: Dict,
        single_constraints: List[str],
        metric_names: List[str],
        nulls: List[str],
    ) -> Dict:
        """Compute main effects for single constraints."""
        main_effects = {}

        for null in nulls:
            main_effects[null] = {}
            for constraint in single_constraints:
                main_effects[null][constraint] = {}
                for metric in metric_names:
                    # Collect effects across betas
                    deltas = []
                    for beta in self.config.betas:
                        key = (null, beta, constraint, metric)
                        if key in effects_index:
                            deltas.append(effects_index[key])

                    if deltas:
                        main_effects[null][constraint][metric] = {
                            "mean": float(np.mean(deltas)),
                            "std": float(np.std(deltas)),
                            "at_beta_1": float(deltas[-1]) if deltas else 0.0,
                        }

        return main_effects

    def _compute_synergy(
        self,
        effects_index: Dict,
        single_constraints: List[str],
        pair_constraints: List[str],
        metric_names: List[str],
        nulls: List[str],
    ) -> Dict:
        """Compute pairwise synergy."""
        synergy = {}

        for null in nulls:
            synergy[null] = {}
            for pair_key in pair_constraints:
                # Parse pair
                parts = pair_key.split("+")
                if len(parts) != 2:
                    continue
                a, b = parts[0], parts[1]

                synergy[null][pair_key] = {}
                for metric in metric_names:
                    # Collect synergy values across betas
                    synergy_vals = []
                    for beta in self.config.betas:
                        # Get individual effects
                        key_a = (null, beta, a, metric)
                        key_b = (null, beta, b, metric)
                        key_ab = (null, beta, pair_key, metric)

                        if all(k in effects_index for k in [key_a, key_b, key_ab]):
                            delta_a = effects_index[key_a]
                            delta_b = effects_index[key_b]
                            delta_ab = effects_index[key_ab]

                            # Synergy = joint - sum of individuals
                            syn = delta_ab - delta_a - delta_b
                            synergy_vals.append(syn)

                    if synergy_vals:
                        synergy[null][pair_key][metric] = {
                            "mean": float(np.mean(synergy_vals)),
                            "std": float(np.std(synergy_vals)),
                            "at_beta_1": float(synergy_vals[-1]) if synergy_vals else 0.0,
                        }

        return synergy

    def _compute_ranking(
        self,
        main_effects: Dict,
        metric_names: List[str],
        nulls: List[str],
    ) -> Dict:
        """Rank constraints by effect size per metric."""
        ranking = {}

        for null in nulls:
            ranking[null] = {}
            if null not in main_effects:
                continue

            for metric in metric_names:
                # Collect (constraint, effect) pairs
                effects = []
                for constraint, metrics in main_effects[null].items():
                    if metric in metrics:
                        effects.append((constraint, abs(metrics[metric]["mean"])))

                # Sort by absolute effect size (descending)
                effects.sort(key=lambda x: x[1], reverse=True)
                ranking[null][metric] = [
                    {"constraint": c, "abs_effect": e} for c, e in effects
                ]

        return ranking


def format_attribution_summary(attribution_data: Dict) -> str:
    """Format attribution data as human-readable summary."""
    lines = []

    for family in ["vector", "matrix"]:
        if family not in attribution_data:
            continue

        data = attribution_data[family]
        if not data.get("main_effects"):
            continue

        lines.append(f"\n## {family.upper()} Attribution\n")

        # Main effects at N0
        if "N0" in data["main_effects"]:
            lines.append("### Main Effects (N0 baseline)\n")
            for constraint, metrics in data["main_effects"]["N0"].items():
                lines.append(f"**{constraint}**:")
                for metric, vals in metrics.items():
                    lines.append(f"  - {metric}: Δ = {vals['mean']:.4f} ± {vals['std']:.4f}")

        # Synergy
        if "N0" in data.get("synergy", {}):
            lines.append("\n### Pairwise Synergy (N0 baseline)\n")
            for pair, metrics in data["synergy"]["N0"].items():
                lines.append(f"**{pair}**:")
                for metric, vals in metrics.items():
                    sign = "+" if vals["mean"] > 0 else ""
                    lines.append(f"  - {metric}: synergy = {sign}{vals['mean']:.4f}")

    return "\n".join(lines)
