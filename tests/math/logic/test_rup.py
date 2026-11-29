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
