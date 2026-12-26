"""Exact dense-matrix oracle for elementary Pauli Clifford conjugation."""

from itertools import product

import pytest
from pydantic import ValidationError
from tests.math.quantum._clifford_oracle import dense, gate_matrix

from jacobian.catalog.models import (
    OperationDomainValidationError,
)
from jacobian.math.quantum._models import (
    ExactQubitPauli,
    PhaseFreeQubitPauli,
    QubitRegister,
)
from jacobian.math.quantum.pauli_clifford._models import (
    PauliCliffordConjugationRequest,
)
from jacobian.math.quantum.pauli_clifford.operations import conjugate_pauli


def test_elementary_gates_match_exact_dense_conjugation() -> None:
    ids = ("a", "b")
    register = QubitRegister(qubit_ids=ids)
    gate_specs = (
        ("H", ("a",)),
        ("H", ("b",)),
        ("S", ("a",)),
        ("S", ("b",)),
        ("CNOT", ("a", "b")),
        ("CNOT", ("b", "a")),
    )
    unitaries = [
        (gate, axes, gate_matrix(gate, axes, ids)) for gate, axes in gate_specs
    ]
    for bits in product((0, 1), repeat=4):
        x, z = bits[:2], bits[2:]
        for phase in range(4):
            pauli = ExactQubitPauli(
                phase_free=PhaseFreeQubitPauli(register=register, x_bits=x, z_bits=z),
                phase=phase,
            )
            source = dense(pauli)
            for gate, qubits, unitary in unitaries:
                actual = conjugate_pauli(pauli, gate, qubits)
                assert actual.register == register
                assert unitary * source * unitary.H == dense(actual), (
                    bits,
                    phase,
                    gate,
                    qubits,
                )


def test_gate_roles_must_bind_to_distinct_register_qubits() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    pauli = ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=(0,), z_bits=(0,)),
        phase=0,
    )
    with pytest.raises(ValidationError) as error:
        PauliCliffordConjugationRequest(pauli=pauli, gate="CNOT", qubits=("q0", "q0"))
    assert error.value.errors()[0]["type"] == "quantum.pauli_clifford.distinct_qubits"


@pytest.mark.parametrize(
    "ids",
    [
        tuple(f"q{i}" for i in range(32)),
        tuple(f"{i:02d}" + "x" * 62 for i in range(32)),
    ],
)
def test_hadamard_reaches_last_axis_at_register_limit(ids: tuple[str, ...]) -> None:
    register = QubitRegister(qubit_ids=ids)
    last, zero = (0,) * 31 + (1,), (0,) * 32
    pauli = ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=last, z_bits=zero),
        phase=0,
    )
    expected = ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=zero, z_bits=last),
        phase=0,
    )
    assert conjugate_pauli(pauli, "H", (ids[-1],)) == expected


def test_elementary_clifford_generators_compose_with_exact_inverses() -> None:
    register = QubitRegister(qubit_ids=("control", "target"))
    source = ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=(1, 1), z_bits=(1, 0)),
        phase=3,
    )

    h_twice = source
    for _ in range(2):
        h_twice = conjugate_pauli(h_twice, "H", ("control",))
    assert h_twice == source

    s_four_times = source
    for _ in range(4):
        s_four_times = conjugate_pauli(s_four_times, "S", ("target",))
    assert s_four_times == source

    cnot_twice = source
    for _ in range(2):
        cnot_twice = conjugate_pauli(
            cnot_twice,
            "CNOT",
            ("target", "control"),
        )
    assert cnot_twice == source


def test_gate_axes_are_bound_to_the_exact_register() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    pauli = ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=(1,), z_bits=(0,)),
        phase=0,
    )
    request = PauliCliffordConjugationRequest(pauli=pauli, gate="H", qubits=("q1",))
    with pytest.raises(OperationDomainValidationError) as exc_info:
        conjugate_pauli(request.pauli, request.gate, request.qubits)
    assert exc_info.value.errors()[0]["type"] == "quantum.pauli_clifford.invalid_axes"
