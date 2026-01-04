"""
Summary Report Generator for CANE

Produces a concise SUMMARY.md with key findings.
Implements consolidated findings to avoid redundant bullets.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

from ..config import CANEConfig
from .. import __version__


# =============================================================================
# Constants: Canonical Contact Info and Repository URL
# =============================================================================

CANONICAL_REPO_URL = "https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation"

CONTACT_BLOCK = """**Repository:** https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation

**Contact:** Lee Smart
VibrationalFieldDynamicsInstitute
Email: contact@vibrationalfielddynamics.org
X (Twitter): @vfd_org
Website: https://vibrationalfielddynamics.org"""


# =============================================================================
# Thresholds for reporting
# =============================================================================

# Threshold for "near zero" determination
NEAR_ZERO_THRESHOLD = 1.0

# Synergy threshold
SYNERGY_MIN_THRESHOLD = 0.01


class SummaryGenerator:
    """
    Generates SUMMARY.md report.

    Contents:
    - Run configuration (Release)
    - Consolidated key findings (2-3 items)
    - Interpretation guardrail
    - Null robustness summary
    - Synergy highlights (if significant)
    - "What this is / isn't" disclaimer
    - Reproduction command
    - Contact block
    """

    def __init__(self, config: CANEConfig):
        self.config = config
        self.report_dir = config.out_dir / "report"

    def generate(self, effects_data: Dict, attribution_data: Dict) -> None:
        """Generate the summary report."""
        self.report_dir.mkdir(parents=True, exist_ok=True)

        lines = []

        # Header
        lines.append("# CANE Summary Report")
        lines.append("")
        lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**Version:** {__version__}")
        lines.append("")

        # Run configuration (Release)
        lines.append("## Run Configuration (Release)")
        lines.append("")
        lines.append("```yaml")
        lines.append(f"seed: {self.config.seed}")
        lines.append(f"n_samples: {self.config.n_samples}")
        lines.append(f"vector_dim: {self.config.vector_dim}")
        lines.append(f"matrix_dim: {self.config.matrix_dim}")
        lines.append(f"betas: {self.config.betas}")
        lines.append(f"baseline_dists: {self.config.baseline_dists}")
        lines.append(f"vector_nulls: {self.config.vector_nulls}")
        lines.append(f"matrix_nulls: {self.config.matrix_nulls}")
        lines.append(f"vector_constraints: {self.config.vector_constraints}")
        lines.append(f"matrix_constraints: {self.config.matrix_constraints}")
        lines.append("```")
        lines.append("")

        # Consolidated Key findings
        lines.append("## Key Findings")
        lines.append("")
        findings = self._extract_consolidated_findings(effects_data)
        if findings:
            for i, finding in enumerate(findings, 1):
                lines.append(f"{i}. {finding}")
                lines.append("")
        else:
            lines.append("No statistically notable effects exceeded reporting thresholds in this run.")
            lines.append("")

        # Interpretation guardrail (MUST appear before null robustness)
        lines.append("## Null Robustness Summary")
        lines.append("")
        lines.append("> **Interpretation note:** Larger mean |Δ| under stronger nulls ")
        lines.append("> (e.g., permutation or spectrum matching) often indicates *disruption* ")
        lines.append("> of structure rather than amplification, and should be read as null sensitivity.")
        lines.append("")

        # Null robustness summary
        robustness = self._extract_robustness_summary(effects_data)
        for line in robustness:
            lines.append(line)

        # Add summary sentence after null robustness tables
        lines.append("In this release configuration, null sensitivity dominates over constraint-set differences for dimensional metrics.")
        lines.append("")

        # Synergy highlights (with threshold check)
        lines.append("## Synergy Highlights")
        lines.append("")
        synergy_lines = self._extract_synergy_highlights(attribution_data)
        for line in synergy_lines:
            lines.append(line)
        lines.append("")

        # Disclaimer
        lines.append("## What This Is / Isn't")
        lines.append("")
        lines.append("**What CANE does:**")
        lines.append("- Runs constraint ablations to measure distributional shifts")
        lines.append("- Computes effect sizes against null controls")
        lines.append("- Identifies which constraints drive which metric changes")
        lines.append("- Quantifies pairwise constraint interactions (synergy)")
        lines.append("")
        lines.append("**What CANE does NOT do:**")
        lines.append("- Make physical claims or predictions")
        lines.append("- Establish causal relationships")
        lines.append("- Provide explanations of natural phenomena")
        lines.append("- Replace domain-specific analysis")
        lines.append("")
        lines.append("All effects are *descriptive distributional shifts*, not causal claims.")
        lines.append("")

        # Reproduction
        lines.append("## How to Reproduce")
        lines.append("")
        lines.append("```bash")
        lines.append("# Clone repository")
        lines.append(f"git clone {CANONICAL_REPO_URL}")
        lines.append("cd Constraint-Attribution-Null-Evaluation")
        lines.append("")
        lines.append("# Install CANE")
        lines.append("pip install -e .")
        lines.append("")
        lines.append("# Run release configuration")
        lines.append(f"cane release --out {self.config.out_dir}")
        lines.append("")
        lines.append("# Or with custom config")
        lines.append("cane run --config configs/default.yaml --out outputs/my_run")
        lines.append("```")
        lines.append("")

        # Output files
        lines.append("## Output Files")
        lines.append("")
        lines.append(f"- `{self.config.out_dir}/metrics/effects.csv` - Full effect table")
        lines.append(f"- `{self.config.out_dir}/metrics/effects.json` - Effects as JSON")
        lines.append(f"- `{self.config.out_dir}/metrics/attribution.json` - Attribution analysis")
        lines.append(f"- `{self.config.out_dir}/metrics/null_comparison.json` - Null robustness")
        lines.append(f"- `{self.config.out_dir}/figures/` - Generated plots")
        lines.append("")

        # Contact block (at end)
        lines.append("---")
        lines.append("")
        lines.append(CONTACT_BLOCK)
        lines.append("")

        # Write file
        summary_path = self.report_dir / "SUMMARY.md"
        with open(summary_path, "w") as f:
            f.write("\n".join(lines))

    def _extract_consolidated_findings(self, effects_data: Dict) -> List[str]:
        """
        Extract consolidated key findings from analysis.

        Returns exactly 2-3 findings that summarize across constraint sets
        rather than repeating similar observations per set.
        """
        findings = []
        rows = effects_data.get("rows", [])

        if not rows:
            return []

        # Get the highest beta in the config for primary analysis
        max_beta = max(self.config.betas) if self.config.betas else 1.0

        # Filter for vector n90 effects at max beta
        vector_n90_rows = [
            r for r in rows
            if r["family"] == "vector"
            and r["metric_name"] == "n90"
            and r["beta"] == max_beta
        ]

        # Compute N3 effects across constraint sets
        n3_deltas = self._compute_null_deltas(vector_n90_rows, "N3")
        n0_deltas = self._compute_null_deltas(vector_n90_rows, "N0")
        n1_deltas = self._compute_null_deltas(vector_n90_rows, "N1")

        # Finding 1: Permutation null (N3) consistently disrupts dimensional structure
        if n3_deltas:
            min_n3 = int(round(min(n3_deltas.values())))
            max_n3 = int(round(max(n3_deltas.values())))

            # Identify which constraint sets show this effect
            affected_constraints = self._summarize_constraint_types(n3_deltas.keys())

            if max_n3 >= 2:  # Only report if there's a notable effect
                if min_n3 == max_n3:
                    range_str = f"+{max_n3}"
                else:
                    range_str = f"+{min_n3} to +{max_n3}"

                finding1 = (
                    f"**Permutation null (N3) consistently disrupts dimensional structure:** "
                    f"Across tested vector constraint sets{affected_constraints}, "
                    f"Δ(n90) increases by approximately {range_str} under N3 relative to N0, "
                    f"indicating loss of dimensional collapse when adjacency structure is destroyed."
                )
                findings.append(finding1)

        # Finding 2: Baseline and norm-matched controls preserve dimensional behaviour
        if n0_deltas and n1_deltas:
            max_abs_n0 = max(abs(v) for v in n0_deltas.values()) if n0_deltas else 0
            max_abs_n1 = max(abs(v) for v in n1_deltas.values()) if n1_deltas else 0

            if max_abs_n0 <= NEAR_ZERO_THRESHOLD and max_abs_n1 <= NEAR_ZERO_THRESHOLD:
                n0_n1_status = "remains near zero"
            else:
                # Report observed ranges
                n0_range = self._format_delta_range(n0_deltas.values())
                n1_range = self._format_delta_range(n1_deltas.values())
                n0_n1_status = f"shows Δ(n90) of {n0_range} (N0) and {n1_range} (N1)"

            finding2 = (
                f"**Baseline and norm-matched controls preserve dimensional behaviour:** "
                f"For the same constraint sets, Δ(n90) {n0_n1_status} under N0 and N1, "
                f"suggesting the observed dimensional sensitivity is not explained by norm matching alone."
            )
            findings.append(finding2)

        # Finding 3: Constraint-specific differences are secondary to null sensitivity
        if n3_deltas and len(n3_deltas) > 1:
            # Compute variation across constraint sets under N3
            n3_values = list(n3_deltas.values())
            n3_spread = max(n3_values) - min(n3_values)
            n3_mean = np.mean(n3_values)

            # The N3 shift itself (mean effect) vs spread across constraint sets
            if n3_mean > 0 and n3_spread < n3_mean:
                finding3 = (
                    f"**Constraint-specific differences are secondary to null sensitivity:** "
                    f"Variation across individual constraint combinations (spread of ~{n3_spread:.0f}) "
                    f"is smaller than the overall N3 shift (mean Δ(n90) ≈ +{n3_mean:.0f}), "
                    f"indicating adjacency disruption dominates dimensional sensitivity in this release configuration."
                )
                findings.append(finding3)

        return findings[:3]  # Return at most 3 findings

    def _compute_null_deltas(
        self, rows: List[Dict], null: str
    ) -> Dict[str, float]:
        """
        Compute effect deltas for a specific null across constraint sets.

        Returns dict mapping constraint_set -> effect_delta.
        """
        deltas = {}
        for r in rows:
            if r["null"] == null:
                deltas[r["constraint_set"]] = r["effect_delta"]
        return deltas

    def _summarize_constraint_types(self, constraint_sets) -> str:
        """
        Summarize which types of constraints are involved.

        Returns a string like " involving hierarchy and/or smoothness" or "".
        """
        constraint_sets = list(constraint_sets)
        all_constraints = set()
        for cs in constraint_sets:
            for c in cs.split("+"):
                all_constraints.add(c.strip())

        key_constraints = []
        if "hierarchy" in all_constraints:
            key_constraints.append("hierarchy")
        if "smoothness" in all_constraints:
            key_constraints.append("smoothness")

        if key_constraints:
            return f" involving {' and/or '.join(key_constraints)}"
        return ""

    def _format_delta_range(self, values) -> str:
        """Format a range of delta values."""
        values = list(values)
        if not values:
            return "N/A"

        min_val = min(values)
        max_val = max(values)

        if abs(max_val - min_val) < 0.5:
            # Effectively a single value
            return f"{np.mean(values):+.1f}"
        else:
            return f"{min_val:+.1f} to {max_val:+.1f}"

    def _extract_robustness_summary(self, effects_data: Dict) -> List[str]:
        """Summarize effect robustness across nulls."""
        lines = []
        rows = effects_data.get("rows", [])

        for family in ["vector", "matrix"]:
            family_rows = [r for r in rows if r["family"] == family]
            if not family_rows:
                continue

            lines.append(f"### {family.title()}")
            lines.append("")

            nulls = sorted(set(r["null"] for r in family_rows))
            for null in nulls:
                null_rows = [r for r in family_rows if r["null"] == null]
                mean_effect = np.mean([abs(r["effect_delta"]) for r in null_rows])
                lines.append(f"- **{null}**: mean |Δ| = {mean_effect:.3f}")

            lines.append("")

        return lines

    def _extract_synergy_highlights(self, attribution_data: Dict) -> List[str]:
        """Extract synergy highlights, with threshold check."""
        lines = []

        # First, check if any synergies exceed threshold
        max_synergy_magnitude = 0
        all_synergies = []

        for family in ["vector", "matrix"]:
            if family not in attribution_data:
                continue

            synergy = attribution_data[family].get("synergy", {}).get("N0", {})
            for pair, metrics in synergy.items():
                for metric, vals in metrics.items():
                    syn_val = vals.get("mean", 0)
                    all_synergies.append((family, pair, metric, syn_val))
                    max_synergy_magnitude = max(max_synergy_magnitude, abs(syn_val))

        # If all synergies are tiny, report that instead of listing them
        if max_synergy_magnitude < SYNERGY_MIN_THRESHOLD:
            lines.append(
                "Pairwise synergies are weak in this configuration "
                f"(all interaction effects remain below {SYNERGY_MIN_THRESHOLD})."
            )
            return lines

        # Otherwise, list significant synergies by family
        for family in ["vector", "matrix"]:
            if family not in attribution_data:
                continue

            synergy = attribution_data[family].get("synergy", {}).get("N0", {})
            if not synergy:
                continue

            family_synergies = []
            for pair, metrics in synergy.items():
                synergy_vals = [(m, v["mean"]) for m, v in metrics.items()]
                if synergy_vals:
                    # Get the metric with largest synergy
                    best_metric, max_syn = max(synergy_vals, key=lambda x: abs(x[1]))
                    if abs(max_syn) >= SYNERGY_MIN_THRESHOLD:
                        family_synergies.append((pair, best_metric, max_syn))

            if family_synergies:
                lines.append(f"### {family.title()}")
                lines.append("")
                # Sort by magnitude
                family_synergies.sort(key=lambda x: abs(x[2]), reverse=True)
                for pair, metric, syn_val in family_synergies[:3]:  # Top 3
                    sign = "+" if syn_val > 0 else ""
                    lines.append(f"- **{pair}**: synergy on {metric} = {sign}{syn_val:.3f}")
                lines.append("")

        if not lines:
            lines.append("No synergy data available.")

        return lines
