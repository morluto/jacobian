"""Exact canonical representatives for stabilizer error cosets."""

from itertools import product

import pytest
from pydantic_core import PydanticCustomError

from jacobian.catalog.models import MathTools, OperationDomainValidationError
from jacobian.math.quantum import (
    CheckSpaceValue,
    PhaseFreeQubitPauli,
    QubitRegister,
    StabilizerErrorCoset,
    stabilizer_error_coset,
    stabilizer_syndrome,
)
from jacobian.math.quantum._models import StabilizerErrorCosetRequest
from jacobian.math.quantum._tools import TOOLS


def _pauli(register: QubitRegister, bits: tuple[int, ...]) -> PhaseFreeQubitPauli:
    n = len(register.qubit_ids)
    return PhaseFreeQubitPauli(register=register, x_bits=bits[:n], z_bits=bits[n:])


def test_canonical_coset_matches_exhaustive_span_and_is_unique() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    zz = _pauli(register, (0, 0, 1, 1))
    checks = CheckSpaceValue(register=register, basis=(zz,))
    for x0, x1, z0, z1 in product((0, 1), repeat=4):
        error = _pauli(register, (x0, x1, z0, z1))
        coset = stabilizer_error_coset(checks, error)
        # Adding ZZ clears the first Z coordinate and flips the other.
        assert coset.check_space == checks
        assert coset.representative == _pauli(register, (x0, x1, 0, z0 ^ z1))
        assert (
            StabilizerErrorCoset.model_validate(coset.model_dump(mode="json")) == coset
        )


def test_coset_rejects_nonisotropic_space_and_foreign_register() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1, 0))
    z = _pauli(register, (0, 1))
    with pytest.raises(OperationDomainValidationError):
        stabilizer_error_coset(CheckSpaceValue(register=register, basis=(x, z)), x)
    foreign_register = QubitRegister(qubit_ids=("other",))
    foreign = _pauli(foreign_register, (1, 0))
    with pytest.raises(OperationDomainValidationError):
        stabilizer_error_coset(CheckSpaceValue(register=register, basis=(z,)), foreign)


def test_serialized_coset_requires_canonical_rref_and_reduced_representative() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1, 0))
    z = _pauli(register, (0, 1))
    with pytest.raises(ValueError):
        StabilizerErrorCoset(
            check_space=CheckSpaceValue(register=register, basis=(z, x)),
            representative=_pauli(register, (0, 0)),
        )
    with pytest.raises(ValueError):
        StabilizerErrorCoset(
            check_space=CheckSpaceValue(register=register, basis=(z,)),
            representative=z,
        )


def test_value_constructor_defers_isotropy_to_the_admitted_operation() -> None:
    register = QubitRegister(qubit_ids=("q",))
    x = _pauli(register, (1, 0))
    z = _pauli(register, (0, 1))
    # ``(x, z)`` is canonical RREF but not isotropic. The constructor stays
    # structural: isotropy is admitted once by the operation, and a consumer
    # re-admits a caller-authored claim only when its result relies on it.
    value = StabilizerErrorCoset(
        check_space=CheckSpaceValue(register=register, basis=(x, z)),
        representative=_pauli(register, (0, 0)),
    )
    assert value.check_space.basis == (x, z)


def test_coset_rejects_a_foreign_register_basis_row() -> None:
    first = QubitRegister(qubit_ids=("q",))
    second = QubitRegister(qubit_ids=("other",))
    row = _pauli(second, (1, 0))
    # A native caller can embed a model-constructed check space whose declared
    # register is A while a basis row lives on B of the same width. The coset
    # validator owns the retained-parent invariant, so it compares every
    # retained row against the declared register.
    forged_check = CheckSpaceValue.model_construct(qubit_register=first, basis=(row,))
    forged = StabilizerErrorCoset.model_construct(
        check_space=forged_check,
        representative=_pauli(first, (0, 0)),
    )
    with pytest.raises(PydanticCustomError) as raised:
        forged.require_canonical_coset()  # type: ignore[operator]
    assert raised.value.type == "stabilizer.error_coset_register"

    with pytest.raises(ValueError):
        StabilizerErrorCoset.model_validate(
            {
                "check_space": CheckSpaceValue.model_construct(
                    qubit_register=first, basis=(row,)
                ),
                "representative": _pauli(first, (0, 0)),
            }
        )


def test_coset_rejects_model_constructed_check_spaces() -> None:
    register = QubitRegister(qubit_ids=("q",))
    error = _pauli(register, (1, 0))
    malformed_spaces = (
        CheckSpaceValue.model_construct(),
        CheckSpaceValue.model_construct(qubit_register=register),
        CheckSpaceValue.model_construct(qubit_register=register, basis="ab"),
        CheckSpaceValue.model_construct(qubit_register=register, basis=(None, "x") * 4),
    )
    for check_space in malformed_spaces:
        with pytest.raises(OperationDomainValidationError):
            stabilizer_error_coset(check_space, error)


def test_catalog_distinguishes_same_syndrome_errors() -> None:
    tools: MathTools = TOOLS
    operation = next(
        tool
        for tool in tools
        if tool.operation_id == "quantum.stabilizer.error_coset.compute"
    )
    assert operation.request_type is StabilizerErrorCosetRequest
    assert operation.result_type is StabilizerErrorCoset
    register = QubitRegister(qubit_ids=("q0", "q1"))
    checks = CheckSpaceValue(register=register, basis=(_pauli(register, (0, 0, 1, 1)),))
    for bits in ((1, 0, 0, 0), (0, 1, 0, 0)):
        error = _pauli(register, bits)
        assert stabilizer_syndrome(checks, error).syndrome == (1,)
        request = StabilizerErrorCosetRequest(check_space=checks, error=error)
        assert operation.run(request) == StabilizerErrorCoset(
            check_space=checks, representative=error
        )
