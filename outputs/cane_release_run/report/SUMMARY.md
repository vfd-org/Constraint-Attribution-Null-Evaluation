# CANE Summary Report

**Generated:** 2026-01-04 01:50:19
**Version:** 1.0.2

## Run Configuration (Release)

```yaml
seed: 1337
n_samples: 2000
vector_dim: 32
matrix_dim: 6
betas: [0.0, 0.25, 0.5, 1.0]
baseline_dists: ['gaussian']
vector_nulls: ['N0', 'N1', 'N3']
matrix_nulls: ['N0', 'N1', 'N2']
vector_constraints: ['smoothness', 'l1', 'hierarchy']
matrix_constraints: ['lowrank', 'l1']
```

## Key Findings

1. **Permutation null (N3) consistently disrupts dimensional structure:** Across tested vector constraint sets involving hierarchy and/or smoothness, Δ(n90) increases by approximately +0 to +4 under N3 relative to N0, indicating loss of dimensional collapse when adjacency structure is destroyed.

2. **Baseline and norm-matched controls preserve dimensional behaviour:** For the same constraint sets, Δ(n90) remains near zero under N0 and N1, suggesting the observed dimensional sensitivity is not explained by norm matching alone.

## Null Robustness Summary

> **Interpretation note:** Larger mean |Δ| under stronger nulls 
> (e.g., permutation or spectrum matching) often indicates *disruption* 
> of structure rather than amplification, and should be read as null sensitivity.

### Vector

- **N0**: mean |Δ| = 0.001
- **N1**: mean |Δ| = 0.054
- **N3**: mean |Δ| = 0.507

### Matrix

- **N0**: mean |Δ| = 0.000
- **N1**: mean |Δ| = 0.797
- **N2**: mean |Δ| = 2.467

In this release configuration, null sensitivity dominates over constraint-set differences for dimensional metrics.

## Synergy Highlights

Pairwise synergies are weak in this configuration (all interaction effects remain below 0.01).

## What This Is / Isn't

**What CANE does:**
- Runs constraint ablations to measure distributional shifts
- Computes effect sizes against null controls
- Identifies which constraints drive which metric changes
- Quantifies pairwise constraint interactions (synergy)

**What CANE does NOT do:**
- Make physical claims or predictions
- Establish causal relationships
- Provide explanations of natural phenomena
- Replace domain-specific analysis

All effects are *descriptive distributional shifts*, not causal claims.

## How to Reproduce

```bash
# Clone repository
git clone https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation
cd Constraint-Attribution-Null-Evaluation

# Install CANE
pip install -e .

# Run release configuration
cane release --out outputs/cane_release_run

# Or with custom config
cane run --config configs/default.yaml --out outputs/my_run
```

## Output Files

- `outputs/cane_release_run/metrics/effects.csv` - Full effect table
- `outputs/cane_release_run/metrics/effects.json` - Effects as JSON
- `outputs/cane_release_run/metrics/attribution.json` - Attribution analysis
- `outputs/cane_release_run/metrics/null_comparison.json` - Null robustness
- `outputs/cane_release_run/figures/` - Generated plots

---

**Repository:** https://github.com/vfd-org/Constraint-Attribution-Null-Evaluation

**Contact:** LeeSmart
VibrationalFieldDynamicsInstitute
Email: contact@vibrationalfielddynamics.org
X (Twitter): @vfd_org
Website: https://vibrationalfielddynamics.org
