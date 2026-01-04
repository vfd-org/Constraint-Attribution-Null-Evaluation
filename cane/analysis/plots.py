"""
Plot Generation for CANE

Creates publication-quality figures for ablation and attribution analysis.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from ..config import CANEConfig
from .metrics import get_metric_names


class PlotGenerator:
    """
    Generates curated plots for CANE analysis.

    Plots:
    1. Constraint × Metric heatmap (effect sizes)
    2. Synergy heatmap (pairwise interactions)
    3. Robustness by null (effect stability across controls)
    4. PCA collapse summary (n90 effects)
    5. ESS vs beta (optional diagnostic)
    """

    def __init__(self, config: CANEConfig):
        self.config = config
        self.fig_dir = config.out_dir / "figures"

        # Style settings
        plt.style.use("seaborn-v0_8-whitegrid")
        self.cmap_diverging = "RdBu_r"
        self.cmap_sequential = "viridis"

    def generate_all(self, effects_data: Dict, attribution_data: Dict) -> None:
        """Generate all plots."""
        self.fig_dir.mkdir(parents=True, exist_ok=True)

        # 1. Constraint × Metric heatmap
        self._plot_effect_heatmap(effects_data, "vector")
        self._plot_effect_heatmap(effects_data, "matrix")

        # 2. Synergy heatmap
        self._plot_synergy_heatmap(attribution_data, "vector")
        self._plot_synergy_heatmap(attribution_data, "matrix")

        # 3. Robustness by null
        self._plot_robustness_by_null(effects_data, "vector")
        self._plot_robustness_by_null(effects_data, "matrix")

        # 4. PCA collapse summary
        self._plot_pca_collapse_summary(effects_data)

        # 5. ESS diagnostic (optional)
        self._plot_ess_diagnostic(effects_data)

    def _plot_effect_heatmap(self, effects_data: Dict, family: str) -> None:
        """
        Plot Constraint × Metric heatmap of effect sizes.

        Aggregates over betas, shows effects at N0 (baseline null).
        """
        rows = [r for r in effects_data["rows"] if r["family"] == family]
        if not rows:
            return

        # Get constraint sets and metrics
        constraint_sets = sorted(set(r["constraint_set"] for r in rows))
        metric_names = get_metric_names(family)

        # Build effect matrix (aggregate over betas, N0 only)
        effect_matrix = np.zeros((len(constraint_sets), len(metric_names)))

        for i, cs in enumerate(constraint_sets):
            for j, metric in enumerate(metric_names):
                deltas = [
                    r["effect_delta"]
                    for r in rows
                    if r["constraint_set"] == cs
                    and r["metric_name"] == metric
                    and r["null"] == "N0"
                ]
                if deltas:
                    effect_matrix[i, j] = np.mean(deltas)

        # Create figure
        fig, ax = plt.subplots(figsize=(10, max(6, len(constraint_sets) * 0.5)))

        # Plot heatmap
        vmax = np.max(np.abs(effect_matrix)) if np.max(np.abs(effect_matrix)) > 0 else 1
        im = ax.imshow(
            effect_matrix,
            cmap=self.cmap_diverging,
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
        )

        # Labels
        ax.set_xticks(range(len(metric_names)))
        ax.set_xticklabels(metric_names, rotation=45, ha="right")
        ax.set_yticks(range(len(constraint_sets)))
        ax.set_yticklabels(constraint_sets)

        ax.set_xlabel("Metric")
        ax.set_ylabel("Constraint Set")
        ax.set_title(f"Effect Sizes: {family.title()} (N0 baseline, mean over β)")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Effect Delta (Δ)")

        # Add value annotations
        for i in range(len(constraint_sets)):
            for j in range(len(metric_names)):
                val = effect_matrix[i, j]
                color = "white" if abs(val) > vmax * 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.tight_layout()
        plt.savefig(self.fig_dir / f"effect_heatmap_{family}.png", dpi=150)
        plt.close()

    def _plot_synergy_heatmap(self, attribution_data: Dict, family: str) -> None:
        """
        Plot pairwise synergy heatmap.
        """
        if family not in attribution_data:
            return

        data = attribution_data[family]
        synergy_data = data.get("synergy", {}).get("N0", {})

        if not synergy_data:
            return

        # Get pairs and metrics
        pairs = sorted(synergy_data.keys())
        if not pairs:
            return

        # Get metrics that have synergy data
        sample_pair = pairs[0]
        metrics = sorted(synergy_data[sample_pair].keys())

        if not metrics:
            return

        # Build synergy matrix
        synergy_matrix = np.zeros((len(pairs), len(metrics)))

        for i, pair in enumerate(pairs):
            for j, metric in enumerate(metrics):
                if metric in synergy_data[pair]:
                    synergy_matrix[i, j] = synergy_data[pair][metric]["mean"]

        # Create figure
        fig, ax = plt.subplots(figsize=(10, max(4, len(pairs) * 0.6)))

        # Plot heatmap
        vmax = np.max(np.abs(synergy_matrix)) if np.max(np.abs(synergy_matrix)) > 0 else 1
        im = ax.imshow(
            synergy_matrix,
            cmap=self.cmap_diverging,
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
        )

        # Labels
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(metrics, rotation=45, ha="right")
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs)

        ax.set_xlabel("Metric")
        ax.set_ylabel("Constraint Pair")
        ax.set_title(f"Pairwise Synergy: {family.title()} (N0 baseline)")

        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Synergy (+ = super-additive)")

        # Annotations
        for i in range(len(pairs)):
            for j in range(len(metrics)):
                val = synergy_matrix[i, j]
                color = "white" if abs(val) > vmax * 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.tight_layout()
        plt.savefig(self.fig_dir / f"synergy_heatmap_{family}.png", dpi=150)
        plt.close()

    def _plot_robustness_by_null(self, effects_data: Dict, family: str) -> None:
        """
        Plot effect robustness across null models.

        Shows how effects change when different controls are applied.
        """
        rows = [r for r in effects_data["rows"] if r["family"] == family]
        if not rows:
            return

        # Focus on key metrics
        if family == "vector":
            key_metrics = ["n90", "gini", "intrinsic_dim"]
        else:
            key_metrics = ["n90", "rank_proxy", "gini"]

        nulls = sorted(set(r["null"] for r in rows))
        constraint_sets = sorted(set(r["constraint_set"] for r in rows))

        # Pick a representative constraint set (the full one)
        full_set = max(constraint_sets, key=len)

        fig, axes = plt.subplots(1, len(key_metrics), figsize=(4 * len(key_metrics), 4))
        if len(key_metrics) == 1:
            axes = [axes]

        for ax, metric in zip(axes, key_metrics):
            for null in nulls:
                deltas = [
                    r["effect_delta"]
                    for r in rows
                    if r["constraint_set"] == full_set
                    and r["metric_name"] == metric
                    and r["null"] == null
                ]
                if deltas:
                    mean_delta = np.mean(deltas)
                    std_delta = np.std(deltas)
                    ax.bar(null, mean_delta, yerr=std_delta, capsize=5, alpha=0.7)

            ax.set_xlabel("Null Model")
            ax.set_ylabel("Effect Delta (Δ)")
            ax.set_title(f"{metric}")
            ax.axhline(y=0, color="k", linestyle="--", alpha=0.3)

        plt.suptitle(f"Effect Robustness Across Nulls: {family.title()} ({full_set})")
        plt.tight_layout()
        plt.savefig(self.fig_dir / f"robustness_by_null_{family}.png", dpi=150)
        plt.close()

    def _plot_pca_collapse_summary(self, effects_data: Dict) -> None:
        """
        Bar plot of n90 effect for each constraint set.

        Shows how different constraints affect PCA dimensionality.
        """
        rows = [r for r in effects_data["rows"] if r["metric_name"] == "n90"]
        if not rows:
            return

        # Group by family and constraint set
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, family in zip(axes, ["vector", "matrix"]):
            family_rows = [r for r in rows if r["family"] == family and r["null"] == "N0"]
            if not family_rows:
                ax.text(0.5, 0.5, f"No data for {family}", ha="center", va="center")
                ax.set_title(f"PCA Collapse (n90): {family.title()}")
                continue

            # Aggregate by constraint set
            constraint_sets = sorted(set(r["constraint_set"] for r in family_rows))
            means = []
            stds = []

            for cs in constraint_sets:
                deltas = [r["effect_delta"] for r in family_rows if r["constraint_set"] == cs]
                means.append(np.mean(deltas))
                stds.append(np.std(deltas))

            # Sort by effect size
            sorted_idx = np.argsort(means)
            constraint_sets = [constraint_sets[i] for i in sorted_idx]
            means = [means[i] for i in sorted_idx]
            stds = [stds[i] for i in sorted_idx]

            # Plot
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(constraint_sets)))
            ax.barh(range(len(constraint_sets)), means, xerr=stds, color=colors, capsize=3)
            ax.set_yticks(range(len(constraint_sets)))
            ax.set_yticklabels(constraint_sets)
            ax.set_xlabel("n90 Effect (Δ)")
            ax.set_title(f"PCA Collapse (n90): {family.title()}")
            ax.axvline(x=0, color="k", linestyle="--", alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.fig_dir / "pca_collapse_summary.png", dpi=150)
        plt.close()

    def _plot_ess_diagnostic(self, effects_data: Dict) -> None:
        """
        Diagnostic plot of ESS vs beta.

        Shows how effective sample size degrades with constraint strength.
        """
        rows = effects_data["rows"]
        if not rows:
            return

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        for ax, family in zip(axes, ["vector", "matrix"]):
            family_rows = [r for r in rows if r["family"] == family and r["null"] == "N0"]
            if not family_rows:
                ax.text(0.5, 0.5, f"No data for {family}", ha="center", va="center")
                ax.set_title(f"ESS vs β: {family.title()}")
                continue

            # Get unique constraint sets
            constraint_sets = sorted(set(r["constraint_set"] for r in family_rows))

            for cs in constraint_sets:
                cs_rows = [r for r in family_rows if r["constraint_set"] == cs]
                # Get unique (beta, ess) pairs
                beta_ess = {}
                for r in cs_rows:
                    beta = r["beta"]
                    if beta not in beta_ess:
                        beta_ess[beta] = r["ess"]

                betas = sorted(beta_ess.keys())
                ess_vals = [beta_ess[b] for b in betas]
                ax.plot(betas, ess_vals, "o-", label=cs, alpha=0.7)

            ax.set_xlabel("β (constraint strength)")
            ax.set_ylabel("Effective Sample Size (ESS)")
            ax.set_title(f"ESS vs β: {family.title()}")
            ax.legend(fontsize=8, loc="upper right")
            ax.set_yscale("log")

        plt.tight_layout()
        plt.savefig(self.fig_dir / "ess_diagnostic.png", dpi=150)
        plt.close()
