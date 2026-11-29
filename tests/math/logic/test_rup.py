"""Finite oracles for the private clausal proof checker."""

from itertools import combinations, product

import pytest

from jacobian.math.logic._rup import require_rup_refutation


def test_refutation_for_every_two_variable_clause_set() -> None:
    clauses = tuple(
        tuple(literal for literal in pair if literal)
        for pair in product((0, -1, 1), (0, -2, 2))
    )
    assignments = tuple(set(model) for model in product((-1, 1), (-2, 2)))
    for size in range(len(clauses) + 1):
        for formula in combinations(clauses, size):
            satisfiable = any(
                all(assignment.intersection(clause) for clause in formula)
                for assignment in assignments
            )
            # Assuming either value of the first variable leaves a formula
            # on at most one variable, where unit propagation detects every
            # conflict. Refuting both choices proves the original formula.
            proof = "1 0\n-1 0\n0"
            if satisfiable:
                with pytest.raises(ValueError, match="does not follow"):
                    require_rup_refutation(
                        formula, 2, proof, work_limit=1000, checkpoint=lambda: None
                    )
            else:
                require_rup_refutation(
                    formula, 2, proof, work_limit=1000, checkpoint=lambda: None
                )


def test_three_literal_clauses_remain_correct_across_proof_steps() -> None:
    clauses = tuple(product((-1, 1), (-2, 2), (-3, 3)))
    # Each pair of opposite third literals derives its common first two.
    # The four derived clauses then refute both choices of the first literal.
    proof = "-1 -2 0\n-1 2 0\n1 -2 0\n1 2 0\n-1 0\n1 0\n0"
    for size in range(len(clauses)):
        for formula in combinations(clauses, size):
            # Removing any full-length clause frees its one assignment.
            with pytest.raises(ValueError, match="does not follow"):
                require_rup_refutation(
                    formula, 3, proof, work_limit=1000, checkpoint=lambda: None
                )
    require_rup_refutation(clauses, 3, proof, work_limit=1000, checkpoint=lambda: None)


def test_complete_assignment_refutation_fits_the_replay_budget() -> None:
    axis = tuple((-index, index) for index in range(1, 9))
    source = tuple(product(*axis))
    # Each clause rules out one assignment. Two clauses that differ only in
    # their final sign resolve to their common prefix, down to the empty clause.
    proof = "\n".join(
        " ".join(map(str, (*prefix, 0)))
        for width in reversed(range(len(axis)))
        for prefix in product(*axis[:width])
    )
    require_rup_refutation(
        source, len(axis), proof, work_limit=150_000, checkpoint=lambda: None
    )
