"""Native admission must classify forged typed values, not raise on them."""

from __future__ import annotations

import pytest

from jacobian.catalog.models import OperationDomainValidationError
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
from jacobian.math.quantum.stabilizer_clifford_sequence.operations import (
    apply_stabilizer_clifford_sequence,
)


def test_forged_sequence_register_gets_domain_error() -> None:
    group = ExactStabilizerGroup(
        register=QubitRegister(qubit_ids=("q0", "q1")), generators=()
    )
    sequence = StabilizerCliffordSequence.model_construct(
        qubit_register=QubitRegister.model_construct(), gates=()
    )
    with pytest.raises(OperationDomainValidationError) as error:
        apply_stabilizer_clifford_sequence(group, sequence)
    assert (
        error.value.errors()[0]["type"]
        == "quantum.stabilizer_clifford_sequence.invalid_register"
    )


def test_missing_pauli_bits_get_domain_error() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    forged = ExactQubitPauli.model_construct(
        phase_free=PhaseFreeQubitPauli.model_construct(qubit_register=register), phase=0
    )
    group = ExactStabilizerGroup.model_construct(
        qubit_register=register, generators=(forged,)
    )
    sequence = StabilizerCliffordSequence(
        register=register, gates=(CliffordGate(gate="H", qubits=("q0",)),)
    )
    with pytest.raises(OperationDomainValidationError) as error:
        apply_stabilizer_clifford_sequence(group, sequence)
    assert (
        error.value.errors()[0]["type"]
        == "quantum.stabilizer_clifford_sequence.invalid_group"
    )
