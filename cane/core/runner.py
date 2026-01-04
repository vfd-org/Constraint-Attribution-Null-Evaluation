"""
CANE Runner - Orchestrates the full experiment pipeline.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import CANEConfig
from ..ablations.enumerate_sets import enumerate_ablation_sets
from ..ablations.run_sets import AblationRunner
from ..analysis.effects import EffectAnalyzer
from ..analysis.attribution import AttributionAnalyzer
from ..analysis.plots import PlotGenerator
from ..report.summary import SummaryGenerator


class CANERunner:
    """
    Orchestrates the full CANE experiment pipeline.

    Coordinates:
    - Ablation set enumeration
    - Running ablations across betas and nulls
    - Effect size computation
    - Attribution and synergy analysis
    - Plot generation
    - Summary report generation
    """

    def __init__(self, config: CANEConfig, verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.results: Dict = {}

    def log(self, message: str) -> None:
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(f"[CANE] {message}")

    def run(self) -> None:
        """Execute the full CANE pipeline."""
        start_time = time.time()

        # Set random seed for reproducibility
        np.random.seed(self.config.seed)

        # Create output directories
        self._setup_output_dirs()

        # Step 1: Enumerate ablation sets
        self.log("Enumerating ablation sets...")
        vector_sets = enumerate_ablation_sets(
            self.config.vector_constraints, family="vector"
        )
        matrix_sets = enumerate_ablation_sets(
            self.config.matrix_constraints, family="matrix"
        )
        self.log(f"  Vector sets: {len(vector_sets)}")
        self.log(f"  Matrix sets: {len(matrix_sets)}")

        # Step 2: Run ablations
        self.log("Running ablations...")
        ablation_runner = AblationRunner(self.config, verbose=self.verbose)

        vector_results = ablation_runner.run_family(
            family="vector",
            constraint_sets=vector_sets,
            nulls=self.config.vector_nulls,
        )

        matrix_results = ablation_runner.run_family(
            family="matrix",
            constraint_sets=matrix_sets,
            nulls=self.config.matrix_nulls,
        )

        self.results["vector"] = vector_results
        self.results["matrix"] = matrix_results

        # Step 3: Compute effect sizes
        self.log("Computing effect sizes...")
        effect_analyzer = EffectAnalyzer(self.config)
        effects_data = effect_analyzer.compute_all_effects(
            vector_results, matrix_results
        )

        # Save effects
        self._save_effects(effects_data)

        # Step 4: Compute attribution and synergy
        self.log("Computing attribution and synergy...")
        attribution_analyzer = AttributionAnalyzer(self.config)
        attribution_data = attribution_analyzer.compute_attribution(effects_data)

        # Save attribution
        self._save_attribution(attribution_data)

        # Step 5: Generate plots
        self.log("Generating plots...")
        plot_generator = PlotGenerator(self.config)
        plot_generator.generate_all(effects_data, attribution_data)

        # Step 6: Generate summary report
        self.log("Generating summary report...")
        summary_generator = SummaryGenerator(self.config)
        summary_generator.generate(effects_data, attribution_data)

        elapsed = time.time() - start_time
        self.log(f"Complete in {elapsed:.1f} seconds")

        # Print summary stats
        print(f"\n{'='*60}")
        print("CANE Run Complete")
        print(f"{'='*60}")
        print(f"Time elapsed: {elapsed:.1f}s")
        print(f"Output directory: {self.config.out_dir}")
        print(f"Effects saved: {self.config.out_dir}/metrics/effects.csv")
        print(f"Attribution saved: {self.config.out_dir}/metrics/attribution.json")
        print(f"Figures saved: {self.config.out_dir}/figures/")
        print(f"Summary saved: {self.config.out_dir}/report/SUMMARY.md")
        print(f"{'='*60}\n")

    def _setup_output_dirs(self) -> None:
        """Create output directory structure."""
        dirs = [
            self.config.out_dir / "metrics",
            self.config.out_dir / "figures",
            self.config.out_dir / "report",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _save_effects(self, effects_data: Dict) -> None:
        """Save effects data to CSV and JSON."""
        import csv

        metrics_dir = self.config.out_dir / "metrics"

        # Save as CSV
        csv_path = metrics_dir / "effects.csv"
        rows = effects_data["rows"]

        if rows:
            fieldnames = list(rows[0].keys())
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        # Save as JSON
        json_path = metrics_dir / "effects.json"
        with open(json_path, "w") as f:
            json.dump(effects_data, f, indent=2, default=str)

        # Save null comparison summary
        null_path = metrics_dir / "null_comparison.json"
        null_comparison = self._compute_null_comparison(effects_data)
        with open(null_path, "w") as f:
            json.dump(null_comparison, f, indent=2, default=str)

    def _save_attribution(self, attribution_data: Dict) -> None:
        """Save attribution data to JSON."""
        json_path = self.config.out_dir / "metrics" / "attribution.json"
        with open(json_path, "w") as f:
            json.dump(attribution_data, f, indent=2, default=str)

    def _compute_null_comparison(self, effects_data: Dict) -> Dict:
        """
        Compute summary comparison across null models.

        Shows which effects survive different null controls.
        """
        rows = effects_data["rows"]

        # Group by constraint_set, metric, and null
        comparison = {}

        for row in rows:
            key = (row["family"], row["constraint_set"], row["metric_name"])
            if key not in comparison:
                comparison[key] = {}

            null = row["null"]
            if null not in comparison[key]:
                comparison[key][null] = []

            comparison[key][null].append(row["effect_delta"])

        # Compute mean effect per null
        summary = []
        for (family, constraint_set, metric_name), null_effects in comparison.items():
            entry = {
                "family": family,
                "constraint_set": constraint_set,
                "metric_name": metric_name,
                "effects_by_null": {},
            }
            for null, deltas in null_effects.items():
                entry["effects_by_null"][null] = {
                    "mean_delta": float(np.mean(deltas)),
                    "std_delta": float(np.std(deltas)),
                    "n_observations": len(deltas),
                }
            summary.append(entry)

        return {"null_comparison": summary}
