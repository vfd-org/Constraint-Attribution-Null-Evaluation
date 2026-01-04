# CANE — Constraint Attribution & Null Evaluation

**Version 1.0.1**

CANE is a software artifact that runs constraint ablations and null hierarchy analysis to determine:

1. **Which constraints drive which structural effects** (attribution)
2. **Which effects survive null controls** (robustness)

## What It Is

CANE is a **constraint experiment tool**. It:

- Runs ablation studies across constraint combinations
- Computes effect sizes against null baselines
- Measures pairwise constraint interactions (synergy)
- Generates reproducible, publication-ready outputs

## What It Is NOT

CANE does **not**:

- Make physical claims or predictions
- Reference particle physics, consciousness, or metaphysics
- Establish causal relationships
- Replace domain-specific analysis

All effects are **descriptive distributional shifts**, not explanations.

## Quickstart

### Installation

```bash
# Clone the repository
git clone https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation.git
cd Constraint-Attribution-Null-Evaluation

# Install in development mode
pip install -e .

# Or install with dev dependencies
pip install -e ".[dev]"
```

### Run Release Configuration

```bash
# Run the curated release configuration (<3 min on CPU)
cane release --out outputs/cane_release_run

# Or with custom config
cane run --config configs/default.yaml --out outputs/my_run
```

### View Results

```bash
# Results are in the output directory
ls outputs/cane_release_run/
#   metrics/effects.csv          # Full effect table
#   metrics/attribution.json     # Attribution analysis
#   metrics/null_comparison.json # Null robustness
#   figures/*.png                # Generated plots
#   report/SUMMARY.md            # Summary report
```

## Understanding the Outputs

### Effects Table (`effects.csv`)

Each row is one (constraint_set, beta, null, metric) combination:

| Column | Description |
|--------|-------------|
| `family` | `vector` or `matrix` |
| `constraint_set` | e.g., `smoothness+l1` |
| `null` | Null model (`N0`, `N1`, `N2`, `N3`) |
| `beta` | Constraint strength |
| `metric_name` | e.g., `n90`, `gini` |
| `effect_delta` | Δ = constrained - baseline |
| `ess` | Effective sample size |

### Attribution (`attribution.json`)

- **Main effects**: Effect of each single constraint
- **Synergy**: Pairwise interaction (super/sub-additive)
- **Ranking**: Constraints ranked by effect size per metric

### Null Hierarchy

| Null | Name | What It Controls |
|------|------|------------------|
| `N0` | Baseline | Raw unconstrained distribution |
| `N1` | Norm-matched | Controls for sample norm distribution |
| `N2` | Spectrum-matched | Controls for singular value spectrum (matrices) |
| `N3` | Permutation | Controls for coordinate ordering (vectors) |

**Interpretation**: If an effect disappears under a null, that null's matched property may explain the effect. Effects that persist are more robust. Note that larger mean |Δ| under stronger nulls often indicates *disruption* of structure rather than amplification.

### Synergy

Synergy measures non-additive constraint interactions:

```
synergy(A, B) = effect(A+B) - effect(A) - effect(B)
```

- **Positive synergy**: Constraints amplify each other
- **Negative synergy**: Constraints are redundant

## Configuration

### Release Config (`configs/release.yaml`)

Optimized for fast runs (<3 min):

```yaml
seed: 1337
n_samples: 2000
betas: [0.0, 0.25, 0.5, 1.0]
vector_constraints: [smoothness, l1, hierarchy]
matrix_constraints: [lowrank, l1]
```

### Default Config (`configs/default.yaml`)

Extended settings for thorough analysis:

```yaml
baseline_dists: [gaussian, uniform]
betas: [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
```

## Dependency on CISE

CANE is designed to work alongside [CISE](https://github.com/vfd-org/constraint-induced-structure) (Constraint-Induced Structure Experiments). While CANE can run standalone, it follows CISE conventions for:

- Baseline sampling (Gaussian/Uniform)
- Constraint definitions (smoothness, L1, hierarchy, lowrank)
- Reweighting method (Boltzmann)
- Core metrics (PCA variance, Gini, rank proxy)

To install CISE:

```bash
pip install git+https://github.com/vfd-org/constraint-induced-structure.git
```

## Metrics

### Vector Metrics

| Metric | Description |
|--------|-------------|
| `n90` | Components for 90% PCA variance |
| `pca_auc` | Area under explained variance curve |
| `intrinsic_dim` | Participation ratio of eigenvalues |
| `gini` | Gini coefficient (sparsity) |
| `silhouette` | Clustering tendency |

### Matrix Metrics

All vector metrics plus:

| Metric | Description |
|--------|-------------|
| `rank_proxy` | Number of significant singular values |
| `condition_number` | σ₁ / σₖ |

## Running Tests

```bash
# Run smoke tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=cane --cov-report=html
```

## Project Structure

```
cane/
├── __init__.py
├── __main__.py
├── cli.py              # Command line interface
├── config.py           # Configuration management
├── core/
│   ├── registry.py     # Constraint/null/metric registries
│   └── runner.py       # Experiment orchestration
├── ablations/
│   ├── enumerate_sets.py  # Ablation set generation
│   └── run_sets.py        # Ablation execution
├── nulls/
│   ├── base.py         # Null model base class
│   ├── baseline.py     # N0: Plain baseline
│   ├── norm_matched.py # N1: Norm-matched
│   ├── spectrum_matched.py  # N2: Spectrum-matched
│   └── permutation.py  # N3: Permutation
├── analysis/
│   ├── metrics.py      # Metric computation
│   ├── effects.py      # Effect size analysis
│   ├── attribution.py  # Attribution & synergy
│   └── plots.py        # Figure generation
└── report/
    └── summary.py      # SUMMARY.md generation
```

## Repository

**GitHub:** https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation

## Contact

**Lee Smart**
VibrationalFieldDynamicsInstitute

- **Email:** contact@vibrationalfielddynamics.org
- **X (Twitter):** [@vfd_org](https://twitter.com/vfd_org)
- **Website:** https://vibrationalfielddynamics.org

## License

MIT License. See [LICENSE](LICENSE) for details.
