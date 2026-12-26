"""Exact stabilizer cosets checked against exhaustive finite enumeration."""

from itertools import product

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.quantum import (
    CheckSpaceValue,
    PhaseFreeQubitPauli,
    QubitRegister,
    stabilizer_error_equivalence,
)


def _pauli(register: QubitRegister, bits: tuple[int, ...]) -> PhaseFreeQubitPauli:
    n = len(register.qubit_ids)
    return PhaseFreeQubitPauli(register=register, x_bits=bits[:n], z_bits=bits[n:])


def test_error_cosets_match_exhaustive_stabilizer_span() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    zz = _pauli(register, (0, 0, 1, 1))
    checks = CheckSpaceValue(register=register, basis=(zz,))
    errors = {bits: _pauli(register, bits) for bits in product((0, 1), repeat=4)}
    span = {(0, 0, 0, 0), (0, 0, 1, 1)}
    for a, b in product(errors, repeat=2):
        left, right = errors[a], errors[b]
        delta = tuple(x ^ y for x, y in zip(a, b, strict=True))
        result = stabilizer_error_equivalence(checks, left, right)
        assert (result.check_space, result.left, result.right) == (checks, left, right)
        assert result.difference == errors[delta]
        assert result.equivalent_mod_stabilizers == (delta in span)


def test_rejects_nonisotropic_checks_and_foreign_register() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1, 0))
    z = _pauli(register, (0, 1))
    with pytest.raises(OperationDomainValidationError):
        stabilizer_error_equivalence(
            CheckSpaceValue(register=register, basis=(x, z)), x, z
        )

    other = QubitRegister(qubit_ids=("other",))
    foreign = _pauli(other, (1, 0))
    with pytest.raises(OperationDomainValidationError):
        stabilizer_error_equivalence(
            CheckSpaceValue(register=register, basis=(z,)), x, foreign
        )


def test_error_equivalence_rejects_model_constructed_check_spaces() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1, 0))
    forged_values = (
        CheckSpaceValue.model_construct(),
        CheckSpaceValue.model_construct(qubit_register=register),
        CheckSpaceValue.model_construct(qubit_register=register, basis="ab"),
        CheckSpaceValue.model_construct(qubit_register=register, basis=(None, "x") * 4),
    )
    for forged in forged_values:
        with pytest.raises(OperationDomainValidationError):
            stabilizer_error_equivalence(forged, x, x)
