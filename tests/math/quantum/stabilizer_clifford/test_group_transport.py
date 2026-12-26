"""Exact Clifford transport of stabilizer groups against tiny matrix arithmetic."""

from __future__ import annotations

from typing import Literal

import pytest
from tests.math.quantum._clifford_oracle import dense, gate_matrix

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.quantum._models import (
    ExactQubitPauli,
    ExactStabilizerGroup,
    PhaseFreeQubitPauli,
    QubitRegister,
)
from jacobian.math.quantum.stabilizer_clifford._models import (
    StabilizerCliffordTransportRequest,
)
from jacobian.math.quantum.stabilizer_clifford._tools import TOOLS
from jacobian.math.quantum.stabilizer_clifford.operations import (
    MAX_STABILIZER_CLIFFORD_RESULT_CELLS,
    conjugate_stabilizer_group,
)


def _pauli(
    register: QubitRegister,
    x: tuple[int, ...],
    z: tuple[int, ...],
    phase: int = 0,
) -> ExactQubitPauli:
    return ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=x, z_bits=z),
        phase=phase,
    )


@pytest.mark.parametrize(
    ("gate", "axes"), [("H", ("q0",)), ("S", ("q1",)), ("CNOT", ("q1", "q0"))]
)
def test_group_transport_matches_independent_dense_matrix_conjugation(
    gate: Literal["H", "S", "CNOT"], axes: tuple[str, ...]
) -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    # Independent Z(q0), X(q1) checks span a commuting exact group.
    source_generators = (
        _pauli(register, (0, 0), (1, 0)),
        _pauli(register, (0, 1), (0, 0)),
    )
    group = ExactStabilizerGroup(register=register, generators=source_generators)
    result = conjugate_stabilizer_group(group, gate, axes)
    unitary = gate_matrix(gate, axes, register.qubit_ids)
    for source, transformed in zip(source_generators, result.generators, strict=True):
        assert dense(transformed) == unitary * dense(source) * unitary.H
    (tool,) = TOOLS
    assert tool.operation_id == "quantum.stabilizer.clifford_gate.conjugate.compute"
    request = StabilizerCliffordTransportRequest(group=group, gate=gate, qubits=axes)
    assert tool.run(request) == result


def test_empty_group_transports_as_trivial_group_and_roundtrips() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    group = ExactStabilizerGroup(register=register, generators=())
    result = conjugate_stabilizer_group(group, "H", ("q0",))
    assert result.generators == ()
    assert ExactStabilizerGroup.model_validate_json(result.model_dump_json()) == result


def test_redundant_source_family_is_reduced_before_transport() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    z = _pauli(register, (0,), (1,))
    group = ExactStabilizerGroup(register=register, generators=(z, z))
    result = conjugate_stabilizer_group(group, "H", ("q0",))
    assert result.generators == (_pauli(register, (1,), (0,)),)


def test_independent_family_order_follows_the_source_presentation() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    z0 = _pauli(register, (0, 0), (1, 0))
    z1 = _pauli(register, (0, 0), (0, 1))
    first_group = ExactStabilizerGroup(register=register, generators=(z0, z1))
    first = conjugate_stabilizer_group(first_group, "H", ("q0",))
    second_group = ExactStabilizerGroup(register=register, generators=(z1, z0))
    second = conjugate_stabilizer_group(second_group, "H", ("q0",))
    # H Z(q0) H† = X(q0) while Z(q1) is untouched. Both results present the
    # same subgroup, but the retained family is not canonicalized, so the
    # serialization follows the source order instead of acting as identity.
    assert first.generators == (_pauli(register, (1, 0), (0, 0)), z1)
    assert second.generators == (z1, _pauli(register, (1, 0), (0, 0)))
    assert first.generators != second.generators


def test_request_schema_publishes_admission_limits() -> None:
    """The published limits must name the unit runtime admission actually uses.

    Admission compares structural result cells against
    ``MAX_STABILIZER_CLIFFORD_RESULT_CELLS`` and never measures encoded bytes, so
    advertising a byte ceiling would promise a delivery guarantee the native
    boundary does not keep. The assertion pins the key name so the two cannot
    drift apart again.
    """
    limits = StabilizerCliffordTransportRequest.model_json_schema()["admission_limits"]
    assert "max_result_compact_json_bytes" not in limits
    assert limits["max_result_cells"] == MAX_STABILIZER_CLIFFORD_RESULT_CELLS
    assert limits == {
        "max_qubits": 32,
        "max_source_generators": 64,
        "max_gate_count": 1,
        "max_work_units": 1_000_000,
        "max_result_cells": 65_536,
    }


def test_forged_group_register_is_rejected_before_native_dereference() -> None:
    forged = ExactStabilizerGroup.model_construct(generators=())
    request = StabilizerCliffordTransportRequest.model_construct(
        group=forged, gate="H", qubits=("q0",)
    )
    with pytest.raises(OperationDomainValidationError) as raised:
        conjugate_stabilizer_group(request.group, request.gate, request.qubits)
    assert raised.value.errors()[0]["type"] == (
        "quantum.stabilizer_clifford.invalid_register"
    )


def test_forged_generator_fields_are_rejected_before_native_dereference() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    forged = ExactQubitPauli.model_construct(
        phase_free=PhaseFreeQubitPauli.model_construct(qubit_register=register),
        phase=0,
    )
    group = ExactStabilizerGroup.model_construct(
        qubit_register=register, generators=(forged,)
    )
    request = StabilizerCliffordTransportRequest.model_construct(
        group=group, gate="H", qubits=("q0",)
    )
    with pytest.raises(OperationDomainValidationError) as raised:
        conjugate_stabilizer_group(request.group, request.gate, request.qubits)
    assert raised.value.errors()[0]["type"] == (
        "quantum.stabilizer_clifford.invalid_group"
    )


def test_forged_request_axes_are_rejected_before_native_dereference() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    z = _pauli(register, (0,), (1,))
    group = ExactStabilizerGroup(register=register, generators=(z,))
    # The malformed arguments are the subject of this test: the native
    # boundary must classify them rather than dereference them.
    with pytest.raises(OperationDomainValidationError) as raised:
        conjugate_stabilizer_group(group, None, ("q0",))  # type: ignore[arg-type]
    assert raised.value.errors()[0]["type"] == (
        "quantum.stabilizer_clifford.invalid_gate"
    )
    with pytest.raises(OperationDomainValidationError) as raised:
        conjugate_stabilizer_group(group, "H", ["q0"])  # type: ignore[arg-type]
    assert raised.value.errors()[0]["type"] == (
        "quantum.stabilizer_clifford.invalid_axes"
    )


def test_dependent_generators_with_minus_identity_are_rejected() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    z = _pauli(register, (0,), (1,))
    minus_z = _pauli(register, (0,), (1,), phase=2)
    group = ExactStabilizerGroup(register=register, generators=(z, minus_z))
    with pytest.raises(OperationDomainValidationError):
        conjugate_stabilizer_group(group, "H", ("q0",))


def test_cnot_axis_roles_are_directional() -> None:
    register = QubitRegister(qubit_ids=("control", "target"))
    source = _pauli(register, (1, 0), (0, 0))
    group = ExactStabilizerGroup(register=register, generators=(source,))
    result = conjugate_stabilizer_group(group, "CNOT", ("control", "target"))
    assert result.generators == (_pauli(register, (1, 1), (0, 0)),)
