"""
CANE Smoke Tests

Minimal tests to verify core functionality works.
"""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from cane.config import CANEConfig
from cane.ablations.enumerate_sets import (
    enumerate_ablation_sets,
    get_constraint_set_key,
    parse_constraint_set_key,
)
from cane.nulls import get_null_model, list_null_models
from cane.nulls.baseline import BaselineNull
from cane.nulls.norm_matched import NormMatchedNull
from cane.nulls.permutation import PermutationNull
from cane.nulls.spectrum_matched import SpectrumMatchedNull
from cane.core.registry import ConstraintRegistry
from cane.core.runner import CANERunner
from cane.analysis.metrics import MetricComputer


class TestAblationEnumeration:
    """Test ablation set enumeration."""

    def test_empty_constraints(self):
        """Empty constraints returns empty list."""
        result = enumerate_ablation_sets([])
        assert result == []

    def test_single_constraint(self):
        """Single constraint returns one set."""
        result = enumerate_ablation_sets(["smoothness"])
        assert result == [("smoothness",)]

    def test_two_constraints(self):
        """Two constraints returns 3 sets."""
        result = enumerate_ablation_sets(["smoothness", "l1"])
        assert len(result) == 3
        assert ("l1",) in result
        assert ("smoothness",) in result
        assert ("l1", "smoothness") in result

    def test_three_constraints(self):
        """Three constraints returns 7 sets."""
        result = enumerate_ablation_sets(["smoothness", "l1", "hierarchy"])
        # 3 singles + 3 pairs + 1 triple = 7
        assert len(result) == 7

    def test_constraint_set_key(self):
        """Constraint set key generation and parsing."""
        cs = ("hierarchy", "l1", "smoothness")
        key = get_constraint_set_key(cs)
        assert key == "hierarchy+l1+smoothness"

        parsed = parse_constraint_set_key(key)
        assert parsed == cs


class TestNullModels:
    """Test null model implementations."""

    @pytest.fixture
    def config(self):
        return CANEConfig(seed=42, n_samples=100, vector_dim=16, matrix_dim=4)

    @pytest.fixture
    def vector_samples(self):
        np.random.seed(42)
        return np.random.randn(100, 16)

    @pytest.fixture
    def matrix_samples(self):
        np.random.seed(42)
        return np.random.randn(100, 4, 4)

    def test_list_null_models(self):
        """All expected nulls are registered."""
        nulls = list_null_models()
        assert "N0" in nulls
        assert "N1" in nulls
        assert "N2" in nulls
        assert "N3" in nulls

    def test_baseline_null_preserves_samples(self, config, vector_samples):
        """N0 returns samples unchanged."""
        null = BaselineNull(config)
        energies = np.random.randn(100)
        result = null.generate(vector_samples, energies, "vector")
        np.testing.assert_array_equal(result, vector_samples)

    def test_norm_matched_preserves_count(self, config, vector_samples):
        """N1 returns same number of samples."""
        null = NormMatchedNull(config)
        energies = np.sum(vector_samples**2, axis=1)  # Use norm as energy proxy
        result = null.generate(vector_samples, energies, "vector")
        assert result.shape == vector_samples.shape

    def test_permutation_preserves_norms(self, config, vector_samples):
        """N3 preserves L2 norms."""
        null = PermutationNull(config)
        energies = np.random.randn(100)
        result = null.generate(vector_samples, energies, "vector")

        # L2 norms should be identical
        original_norms = np.linalg.norm(vector_samples, axis=1)
        permuted_norms = np.linalg.norm(result, axis=1)
        np.testing.assert_array_almost_equal(original_norms, permuted_norms)

    def test_permutation_changes_order(self, config, vector_samples):
        """N3 actually permutes coordinates."""
        null = PermutationNull(config)
        energies = np.random.randn(100)
        result = null.generate(vector_samples, energies, "vector")

        # At least some samples should be different (not all equal)
        differences = np.sum(np.abs(vector_samples - result), axis=1)
        assert np.mean(differences) > 0

    def test_spectrum_matched_matrix_only(self, config, vector_samples):
        """N2 only applies to matrices."""
        null = SpectrumMatchedNull(config)
        assert not null.applies_to("vector")
        assert null.applies_to("matrix")

    def test_spectrum_matched_preserves_shape(self, config, matrix_samples):
        """N2 returns same shape."""
        null = SpectrumMatchedNull(config)
        energies = np.random.randn(100)
        result = null.generate(matrix_samples, energies, "matrix")
        assert result.shape == matrix_samples.shape


class TestConstraints:
    """Test constraint energy functions."""

    @pytest.fixture
    def vector_samples(self):
        np.random.seed(42)
        return np.random.randn(50, 16)

    @pytest.fixture
    def matrix_samples(self):
        np.random.seed(42)
        return np.random.randn(50, 4, 4)

    def test_smoothness_energy(self, vector_samples):
        """Smoothness energy is non-negative."""
        energy = ConstraintRegistry.compute_energy(
            vector_samples, ["smoothness"], family="vector"
        )
        assert np.all(energy >= 0)
        assert energy.shape == (50,)

    def test_l1_energy(self, vector_samples):
        """L1 energy equals sum of absolute values."""
        energy = ConstraintRegistry.compute_energy(
            vector_samples, ["l1"], family="vector"
        )
        expected = np.sum(np.abs(vector_samples), axis=1)
        np.testing.assert_array_almost_equal(energy, expected)

    def test_hierarchy_energy(self, vector_samples):
        """Hierarchy energy is non-negative."""
        energy = ConstraintRegistry.compute_energy(
            vector_samples, ["hierarchy"], family="vector"
        )
        assert np.all(energy >= 0)

    def test_lowrank_energy(self, matrix_samples):
        """Lowrank energy equals nuclear norm."""
        energy = ConstraintRegistry.compute_energy(
            matrix_samples, ["lowrank"], family="matrix"
        )
        # Manually compute nuclear norms
        expected = np.array([
            np.sum(np.linalg.svd(m, compute_uv=False))
            for m in matrix_samples
        ])
        np.testing.assert_array_almost_equal(energy, expected)

    def test_combined_constraints(self, vector_samples):
        """Combined constraints sum energies."""
        e_smooth = ConstraintRegistry.compute_energy(
            vector_samples, ["smoothness"], family="vector"
        )
        e_l1 = ConstraintRegistry.compute_energy(
            vector_samples, ["l1"], family="vector"
        )
        e_both = ConstraintRegistry.compute_energy(
            vector_samples, ["smoothness", "l1"], family="vector"
        )
        np.testing.assert_array_almost_equal(e_both, e_smooth + e_l1)


class TestMetrics:
    """Test metric computation."""

    @pytest.fixture
    def config(self):
        return CANEConfig(seed=42, n_samples=100)

    @pytest.fixture
    def vector_samples(self):
        np.random.seed(42)
        return np.random.randn(100, 16)

    def test_compute_all_metrics(self, config, vector_samples):
        """All expected metrics are computed."""
        computer = MetricComputer(config)
        metrics = computer.compute_all(vector_samples, family="vector")

        assert "n90" in metrics
        assert "pca_auc" in metrics
        assert "intrinsic_dim" in metrics
        assert "gini" in metrics
        assert "silhouette" in metrics

    def test_matrix_specific_metrics(self, config):
        """Matrix metrics include rank_proxy and condition_number."""
        computer = MetricComputer(config)
        np.random.seed(42)
        matrix_samples = np.random.randn(100, 4, 4)
        metrics = computer.compute_all(matrix_samples, family="matrix")

        assert "rank_proxy" in metrics
        assert "condition_number" in metrics

    def test_weighted_metrics(self, config, vector_samples):
        """Weighted metrics run without error."""
        computer = MetricComputer(config)
        weights = np.ones(100) / 100
        metrics = computer.compute_all(vector_samples, weights, family="vector")

        assert "n90" in metrics


class TestRunner:
    """Test the full runner."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for outputs."""
        tmpdir = tempfile.mkdtemp()
        yield Path(tmpdir)
        shutil.rmtree(tmpdir)

    def test_runner_produces_outputs(self, temp_dir):
        """Runner creates expected output files."""
        config = CANEConfig(
            seed=42,
            n_samples=100,  # Small for speed
            vector_dim=8,
            matrix_dim=3,
            betas=[0.0, 0.5, 1.0],
            baseline_dists=["gaussian"],
            vector_nulls=["N0", "N1"],
            matrix_nulls=["N0"],
            vector_constraints=["smoothness", "l1"],
            matrix_constraints=["lowrank"],
            out_dir=temp_dir,
        )

        runner = CANERunner(config, verbose=False)
        runner.run()

        # Check output files exist
        assert (temp_dir / "metrics" / "effects.csv").exists()
        assert (temp_dir / "metrics" / "effects.json").exists()
        assert (temp_dir / "metrics" / "attribution.json").exists()
        assert (temp_dir / "metrics" / "null_comparison.json").exists()
        assert (temp_dir / "report" / "SUMMARY.md").exists()

        # Check at least some figures
        figures = list((temp_dir / "figures").glob("*.png"))
        assert len(figures) >= 4

        # Check SUMMARY.md contains required elements
        summary_path = temp_dir / "report" / "SUMMARY.md"
        summary_content = summary_path.read_text()

        # Must contain interpretation guardrail
        assert "Interpretation note" in summary_content
        assert "disruption" in summary_content.lower()

        # Must contain contact block
        assert "vibrationalfielddynamics.org" in summary_content
        assert "vfd-org/Constraint-Attribution-Null-Evaluation" in summary_content

        # Must have Key Findings section with consolidated format (not repetitive bullets)
        assert "## Key Findings" in summary_content

        # Must NOT have 5 repeated bullets of the old pattern
        # (ensure "Δ(n90) shifts from" appears at most once)
        old_pattern_count = summary_content.count("Δ(n90) shifts from")
        assert old_pattern_count <= 1, f"Found {old_pattern_count} instances of old pattern"

        # Should have "Run Configuration (Release)" label
        assert "Run Configuration (Release)" in summary_content

        # Should have null robustness summary sentence
        assert "null sensitivity dominates" in summary_content


class TestConfig:
    """Test configuration handling."""

    def test_release_defaults(self):
        """Release defaults have expected values."""
        config = CANEConfig.release_defaults()
        assert config.seed == 1337
        assert config.n_samples == 2000  # Optimized for <3 min runtime
        assert config.vector_dim == 32
        assert config.matrix_dim == 6

    def test_yaml_roundtrip(self):
        """Config can be saved and loaded from YAML."""
        config = CANEConfig.release_defaults()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.yaml"
            config.to_yaml(path)

            loaded = CANEConfig.from_yaml(path)
            assert loaded.seed == config.seed
            assert loaded.n_samples == config.n_samples
            assert loaded.betas == config.betas


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
