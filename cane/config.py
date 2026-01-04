"""
CANE Configuration Management
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class CANEConfig:
    """Configuration for a CANE experiment run."""

    # Random seed for reproducibility
    seed: int = 1337

    # Sample sizes
    n_samples: int = 5000

    # Vector parameters
    vector_dim: int = 32

    # Matrix parameters
    matrix_dim: int = 6

    # Baseline distributions to test
    baseline_dists: List[str] = field(default_factory=lambda: ["gaussian"])

    # Beta values for reweighting sweep
    betas: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 1.0])

    # Null models to run
    vector_nulls: List[str] = field(default_factory=lambda: ["N0", "N1", "N3"])
    matrix_nulls: List[str] = field(default_factory=lambda: ["N0", "N1", "N2"])

    # Constraints to test
    vector_constraints: List[str] = field(
        default_factory=lambda: ["smoothness", "l1", "hierarchy"]
    )
    matrix_constraints: List[str] = field(
        default_factory=lambda: ["lowrank", "l1"]
    )

    # Output directory
    out_dir: Path = field(default_factory=lambda: Path("outputs/cane_run"))

    # Optional: minimum ESS threshold for warnings
    min_ess_threshold: float = 100.0

    # Norm matching bins for N1 null
    norm_bins: int = 20

    # Rank threshold factor for matrix rank proxy
    rank_threshold_factor: float = 1e-2

    # Clustering k range for silhouette
    cluster_k_min: int = 2
    cluster_k_max: int = 6

    @classmethod
    def from_yaml(cls, path: Path) -> "CANEConfig":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        # Convert out_dir to Path if present
        if "out_dir" in data:
            data["out_dir"] = Path(data["out_dir"])

        return cls(**data)

    def to_yaml(self, path: Path) -> None:
        """Save configuration to a YAML file."""
        data = {
            "seed": self.seed,
            "n_samples": self.n_samples,
            "vector_dim": self.vector_dim,
            "matrix_dim": self.matrix_dim,
            "baseline_dists": self.baseline_dists,
            "betas": self.betas,
            "vector_nulls": self.vector_nulls,
            "matrix_nulls": self.matrix_nulls,
            "vector_constraints": self.vector_constraints,
            "matrix_constraints": self.matrix_constraints,
            "out_dir": str(self.out_dir),
            "min_ess_threshold": self.min_ess_threshold,
            "norm_bins": self.norm_bins,
            "rank_threshold_factor": self.rank_threshold_factor,
            "cluster_k_min": self.cluster_k_min,
            "cluster_k_max": self.cluster_k_max,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def release_defaults(cls) -> "CANEConfig":
        """Return the curated release configuration."""
        return cls(
            seed=1337,
            n_samples=2000,
            vector_dim=32,
            matrix_dim=6,
            baseline_dists=["gaussian"],
            betas=[0.0, 0.25, 0.5, 1.0],
            vector_nulls=["N0", "N1", "N3"],
            matrix_nulls=["N0", "N1", "N2"],
            vector_constraints=["smoothness", "l1", "hierarchy"],
            matrix_constraints=["lowrank", "l1"],
            out_dir=Path("outputs/cane_release_run"),
        )

    @classmethod
    def default_config(cls) -> "CANEConfig":
        """Return the default configuration with more options."""
        return cls(
            seed=1337,
            n_samples=5000,
            vector_dim=32,
            matrix_dim=6,
            baseline_dists=["gaussian", "uniform"],
            betas=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0],
            vector_nulls=["N0", "N1", "N3"],
            matrix_nulls=["N0", "N1", "N2"],
            vector_constraints=["smoothness", "l1", "hierarchy"],
            matrix_constraints=["lowrank", "l1"],
            out_dir=Path("outputs/cane_run"),
        )

    def to_dict(self) -> dict:
        """Convert config to dictionary for reporting."""
        return {
            "seed": self.seed,
            "n_samples": self.n_samples,
            "vector_dim": self.vector_dim,
            "matrix_dim": self.matrix_dim,
            "baseline_dists": self.baseline_dists,
            "betas": self.betas,
            "vector_nulls": self.vector_nulls,
            "matrix_nulls": self.matrix_nulls,
            "vector_constraints": self.vector_constraints,
            "matrix_constraints": self.matrix_constraints,
            "out_dir": str(self.out_dir),
        }
