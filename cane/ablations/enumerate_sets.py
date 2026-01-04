"""
Ablation Set Enumeration

Generates all constraint combinations for ablation studies:
- Single constraints
- Pairwise combinations
- Full constraint sets
"""

from itertools import combinations
from typing import List, Tuple


def enumerate_ablation_sets(
    constraints: List[str], family: str = "vector"
) -> List[Tuple[str, ...]]:
    """
    Enumerate all non-empty subsets of constraints for ablation.

    Args:
        constraints: List of constraint names (e.g., ["smoothness", "l1", "hierarchy"])
        family: "vector" or "matrix" - used for labeling/filtering if needed

    Returns:
        List of tuples, each tuple is a constraint set to test.
        Ordered from single constraints, to pairs, to full set.

    Example:
        >>> enumerate_ablation_sets(["smoothness", "l1", "hierarchy"])
        [
            ("smoothness",),
            ("l1",),
            ("hierarchy",),
            ("l1", "smoothness"),
            ("hierarchy", "smoothness"),
            ("hierarchy", "l1"),
            ("hierarchy", "l1", "smoothness"),
        ]
    """
    if not constraints:
        return []

    all_sets = []

    # Generate all non-empty subsets, ordered by size
    for r in range(1, len(constraints) + 1):
        for combo in combinations(sorted(constraints), r):
            all_sets.append(tuple(sorted(combo)))

    return all_sets


def get_constraint_set_key(constraint_set: Tuple[str, ...]) -> str:
    """
    Generate a string key for a constraint set.

    Args:
        constraint_set: Tuple of constraint names

    Returns:
        String key like "smoothness+l1" or "smoothness" (single)
    """
    return "+".join(sorted(constraint_set))


def parse_constraint_set_key(key: str) -> Tuple[str, ...]:
    """
    Parse a constraint set key back to a tuple.

    Args:
        key: String key like "smoothness+l1"

    Returns:
        Tuple of constraint names
    """
    return tuple(sorted(key.split("+")))


def enumerate_vector_sets(
    constraints: List[str] = None,
) -> List[Tuple[str, ...]]:
    """
    Convenience function for vector constraint enumeration.

    Default constraints: smoothness, l1, hierarchy
    """
    if constraints is None:
        constraints = ["smoothness", "l1", "hierarchy"]
    return enumerate_ablation_sets(constraints, family="vector")


def enumerate_matrix_sets(
    constraints: List[str] = None,
) -> List[Tuple[str, ...]]:
    """
    Convenience function for matrix constraint enumeration.

    Default constraints: lowrank, l1
    """
    if constraints is None:
        constraints = ["lowrank", "l1"]
    return enumerate_ablation_sets(constraints, family="matrix")


def get_single_constraints(constraint_sets: List[Tuple[str, ...]]) -> List[str]:
    """
    Extract single-constraint sets from enumeration.

    Used for computing main effects.
    """
    return [cs[0] for cs in constraint_sets if len(cs) == 1]


def get_pair_constraints(
    constraint_sets: List[Tuple[str, ...]]
) -> List[Tuple[str, str]]:
    """
    Extract pair-constraint sets from enumeration.

    Used for computing pairwise synergy.
    """
    return [cs for cs in constraint_sets if len(cs) == 2]
