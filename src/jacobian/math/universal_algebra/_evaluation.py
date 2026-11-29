"""Evaluate finite algebra terms after source and assignment admission."""

from .values import (
    ApplicationTerm,
    FiniteAlgebra,
    FlatTerm,
    VariableTerm,
    _dense_table_index,
)


def _evaluate_node(
    algebra: FiniteAlgebra,
    term: FlatTerm,
    assignment: dict[int, int],
    n: int,
    index: int,
    memo: dict[int, int],
) -> int:
    if index in memo:
        return memo[index]
    node = term.nodes[index]
    if isinstance(node, VariableTerm):
        if node.variable_id not in assignment:
            raise ValueError("incomplete assignment")
        value = assignment[node.variable_id]
        memo[index] = value
        return value
    if isinstance(node, ApplicationTerm):
        args = tuple(
            _evaluate_node(algebra, term, assignment, n, c, memo) for c in node.children
        )
        cell_index = _dense_table_index(args, n)
        value = algebra.tables[node.operation][cell_index]
        memo[index] = value
        return value
    raise RuntimeError("closed term union admitted an unknown node")


def _evaluate_term_unchecked(
    algebra: FiniteAlgebra, term: FlatTerm, assignment: dict[int, int]
) -> int:
    """Evaluate a term after the caller has completed source-bound admission."""

    return _evaluate_node(
        algebra,
        term,
        assignment,
        len(algebra.carrier),
        term.root,
        {},
    )
