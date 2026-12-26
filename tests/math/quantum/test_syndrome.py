"""Exact syndrome values on bounded binary stabilizer check spaces."""

from itertools import product

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.quantum import (
    CheckSpaceValue,
    PhaseFreeQubitPauli,
    QubitRegister,
    stabilizer_error_equivalence,
    stabilizer_syndrome,
)


def _pauli(
    register: QubitRegister, x: tuple[int, ...], z: tuple[int, ...]
) -> PhaseFreeQubitPauli:
    return PhaseFreeQubitPauli(register=register, x_bits=x, z_bits=z)


def test_syndromes_match_direct_symplectic_oracle_for_every_two_qubit_error() -> None:
    register = QubitRegister(qubit_ids=("a", "b"))
    # A dependent presentation must produce one canonical check coordinate.
    zz = _pauli(register, (0, 0), (1, 1))
    checks = CheckSpaceValue(register=register, basis=(zz, zz))
    for bits in product((0, 1), repeat=4):
        error = _pauli(register, bits[:2], bits[2:])
        result = stabilizer_syndrome(checks, error)
        assert result.error == error
        expected = (
            bits[0] ^ bits[1]
        )  # ZZ anticommutes with an odd number of X components.
        assert result.syndrome == (expected,)
        assert result.zero_syndrome is (expected == 0)
        assert result.check_space.basis == (zz,)
        restored = type(result).model_validate_json(result.model_dump_json())
        assert restored == result


def test_zero_syndrome_does_not_claim_stabilizer_equivalence() -> None:
    register = QubitRegister(qubit_ids=("a", "b"))
    zz = _pauli(register, (0, 0), (1, 1))
    check_space = CheckSpaceValue(register=register, basis=(zz,))
    identity = _pauli(register, (0, 0), (0, 0))
    logical_z = _pauli(register, (0, 0), (1, 0))
    identity_result = stabilizer_syndrome(check_space, identity)
    logical_result = stabilizer_syndrome(check_space, logical_z)
    assert identity_result.syndrome == logical_result.syndrome == (0,)
    assert not stabilizer_error_equivalence(
        check_space, identity, logical_z
    ).equivalent_mod_stabilizers


def test_empty_check_space_has_empty_zero_syndrome() -> None:
    register = QubitRegister(qubit_ids=("q",))
    error = _pauli(register, (1,), (1,))
    result = stabilizer_syndrome(CheckSpaceValue(register=register, basis=()), error)
    assert result.syndrome == ()
    assert result.zero_syndrome is True


def test_syndrome_rejects_nonisotropic_or_foreign_register_inputs() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1,), (0,))
    z = _pauli(register, (0,), (1,))
    with pytest.raises(OperationDomainValidationError) as raised:
        stabilizer_syndrome(CheckSpaceValue(register=register, basis=(x, z)), x)
    assert raised.value.errors()[0]["type"] == "quantum.stabilizer.not_isotropic"

    foreign = QubitRegister(qubit_ids=("other",))
    with pytest.raises(OperationDomainValidationError) as raised:
        stabilizer_syndrome(
            CheckSpaceValue(register=register, basis=(z,)),
            _pauli(foreign, (1,), (0,)),
        )
    assert raised.value.errors()[0]["type"] == "quantum.pauli.register_mismatch"
