"""Finite Clifford sequence composition and action against exact matrices."""

from __future__ import annotations

import pytest
import sympy as sp
from tests.math.quantum._clifford_oracle import dense, gate_matrix

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.quantum._models import (
    ExactQubitPauli,
    ExactStabilizerGroup,
    PhaseFreeQubitPauli,
    QubitRegister,
)
from jacobian.math.quantum.stabilizer_clifford_sequence._models import (
    CliffordGate,
    StabilizerCliffordSequence,
)
from jacobian.math.quantum.stabilizer_clifford_sequence._tools import TOOLS
from jacobian.math.quantum.stabilizer_clifford_sequence.operations import (
    apply_stabilizer_clifford_sequence,
    compose_stabilizer_clifford_sequences,
)


def _generated_group(generators: tuple[sp.Matrix, ...]) -> set[sp.ImmutableMatrix]:
    values = {sp.ImmutableMatrix(sp.eye(4))}
    for generator in generators:
        values |= {sp.ImmutableMatrix(value * generator) for value in values}
    return values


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


def test_sequence_action_matches_independent_exact_matrix_conjugation() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    source_generators = (
        _pauli(register, (0, 0), (1, 0)),
        _pauli(register, (0, 1), (0, 0)),
    )
    group = ExactStabilizerGroup(register=register, generators=source_generators)
    sequence = StabilizerCliffordSequence(
        register=register,
        gates=(
            CliffordGate(gate="H", qubits=("q0",)),
            CliffordGate(gate="S", qubits=("q1",)),
            CliffordGate(gate="CNOT", qubits=("q1", "q0")),
            CliffordGate(gate="H", qubits=("q1",)),
            CliffordGate(gate="S", qubits=("q0",)),
        ),
    )
    result = apply_stabilizer_clifford_sequence(group, sequence)

    unitary = sp.eye(4)
    for gate in sequence.gates:
        unitary = gate_matrix(gate.gate, gate.qubits, register.qubit_ids) * unitary
    expected = tuple(unitary * dense(row) * unitary.H for row in source_generators)
    assert _generated_group(
        tuple(dense(row) for row in result.generators)
    ) == _generated_group(expected)
    tool = next(
        t
        for t in TOOLS
        if t.operation_id == "quantum.stabilizer.clifford_sequence.apply.compute"
    )
    assert tool.run(tool.request_type(group=group, sequence=sequence)) == result
    assert ExactStabilizerGroup.model_validate_json(result.model_dump_json()) == result


def test_sequence_composition_has_empty_identity_and_application_order() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    empty = StabilizerCliffordSequence(register=register, gates=())
    left = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="H", qubits=("q0",)),),
    )
    right = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="S", qubits=("q1",)),),
    )
    compose = compose_stabilizer_clifford_sequences
    assert compose(empty, left) == left
    assert compose(left, empty) == left
    combined = compose(left, right)
    assert combined.gates == (*left.gates, *right.gates)
    tool = next(
        t
        for t in TOOLS
        if t.operation_id == "quantum.stabilizer.clifford_sequence.compose.compute"
    )
    assert tool.run(tool.request_type(left=left, right=right)) == combined
    assert (
        StabilizerCliffordSequence.model_validate_json(combined.model_dump_json())
        == combined
    )
    third = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="CNOT", qubits=("q0", "q1")),),
    )
    left_associated = compose(combined, third)
    right_associated = compose(left, compose(right, third))
    assert left_associated == right_associated


def test_composed_action_matches_sequential_group_action() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    source = ExactStabilizerGroup(
        register=register,
        generators=(
            _pauli(register, (0, 0), (1, 0)),
            _pauli(register, (0, 1), (0, 0)),
        ),
    )
    left = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="H", qubits=("q0",)),),
    )
    right = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="CNOT", qubits=("q0", "q1")),),
    )
    combined = compose_stabilizer_clifford_sequences(left, right)
    combined_group = apply_stabilizer_clifford_sequence(source, combined)
    after_left = apply_stabilizer_clifford_sequence(source, left)
    after_both = apply_stabilizer_clifford_sequence(after_left, right)
    assert _generated_group(tuple(dense(row) for row in combined_group.generators)) == (
        _generated_group(tuple(dense(row) for row in after_both.generators))
    )


def test_redundant_rows_are_canonicalized_before_result_size_admission() -> None:
    register = QubitRegister(
        qubit_ids=tuple("q" * 62 + f"{index:02}" for index in range(32))
    )
    generator = _pauli(register, (1,) + (0,) * 31, (0,) * 32)
    group = ExactStabilizerGroup(register=register, generators=(generator,) * 4)
    sequence = StabilizerCliffordSequence(register=register, gates=())

    result = apply_stabilizer_clifford_sequence(group, sequence)

    assert result.generators == (generator,)
    assert ExactStabilizerGroup.model_validate_json(result.model_dump_json()) == result


def test_empty_group_with_many_gates_does_not_charge_register_bytes_per_gate() -> None:
    register = QubitRegister(
        qubit_ids=tuple("q" * 62 + f"{index:02}" for index in range(32))
    )
    group = ExactStabilizerGroup(register=register, generators=())
    sequence = StabilizerCliffordSequence(
        register=register,
        gates=(CliffordGate(gate="H", qubits=(register.qubit_ids[0],)),) * 30,
    )
    result = apply_stabilizer_clifford_sequence(group, sequence)
    assert result.generators == ()
    assert result.qubit_register == register


@pytest.mark.parametrize(
    "sequence",
    [
        StabilizerCliffordSequence.model_construct(gates=()),
        StabilizerCliffordSequence.model_construct(qubit_register=None, gates=()),
    ],
)
def test_malformed_native_sequence_fields_raise_domain_error(
    sequence: StabilizerCliffordSequence,
) -> None:
    register = QubitRegister(qubit_ids=("q0",))
    group = ExactStabilizerGroup(register=register, generators=())
    with pytest.raises(OperationDomainValidationError) as error:
        apply_stabilizer_clifford_sequence(group, sequence)
    assert error.value.errors()[0]["type"] == (
        "quantum.stabilizer_clifford_sequence.invalid_register"
    )


def test_empty_sequence_is_identity_on_a_stabilizer_group() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    group = ExactStabilizerGroup(
        register=register,
        generators=(
            _pauli(register, (0, 0), (1, 0)),
            _pauli(register, (0, 1), (0, 0)),
        ),
    )
    identity = StabilizerCliffordSequence(register=register, gates=())
    result = apply_stabilizer_clifford_sequence(group, identity)
    assert _generated_group(tuple(dense(row) for row in result.generators)) == (
        _generated_group(tuple(dense(row) for row in group.generators))
    )


def test_composition_rejects_sequence_longer_than_admitted_bound() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    h = CliffordGate(gate="H", qubits=("q0",))
    left = StabilizerCliffordSequence(register=register, gates=(h,) * 65)
    right = StabilizerCliffordSequence(register=register, gates=(h,) * 64)
    with pytest.raises(OperationResourceAdmissionError) as error:
        compose_stabilizer_clifford_sequences(left, right)
    assert (
        error.value.errors()[0]["type"]
        == "quantum.stabilizer_clifford_sequence.composition_too_long"
    )


def test_owner_local_manifest_publishes_both_sequence_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "quantum.stabilizer.clifford_sequence.compose.compute",
        "quantum.stabilizer.clifford_sequence.apply.compute",
    }
