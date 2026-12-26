"""Tests for Markov chain communicating class decomposition."""

from __future__ import annotations

from fractions import Fraction

import pytest

from jacobian._exact import CanonicalRational
from jacobian.math.matrices.values import RationalMatrix
from jacobian.math.probability.markov_chains import operations
from jacobian.math.probability.markov_chains._models import (
    TransitionMatrixRequest,
)
from jacobian.math.probability.markov_chains._tools import (
    TOOLS,
    compute_communicating_classes,
)

_C = CanonicalRational.from_fraction


def _matrix(rows: list[list[Fraction]]) -> TransitionMatrixRequest:
    return TransitionMatrixRequest(
        matrix=RationalMatrix(entries=tuple(tuple(_C(f) for f in row) for row in rows))
    )


def test_operation_in_catalog() -> None:
    ids = {tool.operation_id for tool in TOOLS}
    assert "probability.markov_chain.communicating_classes.compute" in ids


@pytest.mark.parametrize(
    ("rows", "classes", "indices"),
    [
        ([[1]], (((0,), True),), (0,)),
        ([[1, 0], [0, 1]], (((0,), True), ((1,), True)), None),
        ([[Fraction(1, 2)] * 2] * 2, (((0, 1), True),), (0, 0)),
        # 1 -> 2 -> 0. Topological order differs from the original state axis.
        (
            [[1, 0, 0], [0, 0, 1], [1, 0, 0]],
            (((1,), False), ((2,), False), ((0,), True)),
            (2, 0, 1),
        ),
    ],
)
def test_communicating_classes_and_state_map(
    rows: list[list[int | Fraction]],
    classes: tuple[tuple[tuple[int, ...], bool], ...],
    indices: tuple[int, ...] | None,
) -> None:
    request = _matrix([[Fraction(x) for x in row] for row in rows])
    result = compute_communicating_classes(request)
    assert result.transition_matrix == request.matrix
    if indices is None:  # Two absorbing states have no relative topological order.
        assert set(result.classes) == set(classes)
        assert result.classes[result.state_class[0]][0] == (0,)
        assert result.classes[result.state_class[1]][0] == (1,)
    else:
        assert result.classes == classes
        assert result.state_class == indices
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_producer_derives_scc_partition_once(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _matrix([[Fraction(0), Fraction(1)], [Fraction(0), Fraction(1)]])
    original = operations._derive_communicating_classes
    calls = 0

    def counted(matrix):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(matrix)

    monkeypatch.setattr(operations, "_derive_communicating_classes", counted)
    result = compute_communicating_classes(request)

    assert result.classes == (((0,), False), ((1,), True))
    assert result.state_class == (0, 1)
    assert calls == 1
