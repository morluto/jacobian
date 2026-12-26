from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.quantum._models import (
    ExactQubitPauli,
    ExactStabilizerGroup,
    QubitRegister,
    StabilizerCodeRequest,
)
from jacobian.math.quantum.operations import stabilizer_code_compute


def _pauli(
    register: QubitRegister,
    x: tuple[int, ...],
    z: tuple[int, ...],
    phase: int = 0,
) -> ExactQubitPauli:
    from jacobian.math.quantum._models import PhaseFreeQubitPauli

    return ExactQubitPauli(
        phase_free=PhaseFreeQubitPauli(register=register, x_bits=x, z_bits=z),
        phase=phase,
    )


def _bell_projector(generators: tuple[ExactQubitPauli, ...]) -> np.ndarray:
    """Tensor-product oracle in the public i^phase X^x Z^z convention."""
    identity = np.eye(4, dtype=complex)
    projector = identity
    for generator in generators:
        matrix = np.array([[1j**generator.phase]])
        for x, z in zip(
            generator.phase_free.x_bits, generator.phase_free.z_bits, strict=True
        ):
            flip = np.array([[0, 1], [1, 0]]) if x else np.eye(2)
            matrix = np.kron(matrix, flip @ np.diag([1, (-1) ** z]))
        projector = projector @ (identity + matrix) / 2
    return projector


def test_bell_characters_and_equivalent_generator_bases() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    xx = _pauli(register, (1, 1), (0, 0))
    zz = _pauli(register, (0, 0), (1, 1))
    minus_yy = _pauli(register, (1, 1), (1, 1))
    group = ExactStabilizerGroup(register=register, generators=(xx, zz))
    for sign in (1, -1):
        code = stabilizer_code_compute(group, (sign, 1))
        alternative = stabilizer_code_compute(
            ExactStabilizerGroup(register=register, generators=(xx, minus_yy)),
            (sign, sign),
        )
        assert alternative == code
        assert code.logical_qubits == 0
        assert code.group.generators == (
            _pauli(register, (1, 1), (0, 0), 0 if sign == 1 else 2),
            zz,
        )
        state = [1, 0, 0, sign]
        np.testing.assert_array_equal(
            _bell_projector(code.group.generators), np.outer(state, state) / 2
        )
    np.testing.assert_array_equal(
        _bell_projector((xx, minus_yy)), _bell_projector((xx, zz))
    )


def test_negative_generator_and_character_are_canonicalized_together() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    negative_z = _pauli(register, (0,), (1,), phase=2)
    negative_group = ExactStabilizerGroup(register=register, generators=(negative_z,))
    value = stabilizer_code_compute(negative_group, (-1,))

    assert value.group.generators == (_pauli(register, (0,), (1,)),)


def test_character_requires_one_strict_sign_per_generator() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    group = ExactStabilizerGroup(
        register=register, generators=(_pauli(register, (0,), (1,)),)
    )
    with pytest.raises(ValidationError):
        StabilizerCodeRequest(group=group, generator_eigenvalues=(0,))
    with pytest.raises(ValidationError):
        StabilizerCodeRequest(group=group, generator_eigenvalues=())


def test_no_checks_preserve_the_entire_register() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    value = stabilizer_code_compute(
        ExactStabilizerGroup(register=register, generators=()), ()
    )
    assert value.logical_qubits == 2
    assert value.group.generators == ()


def test_maximum_register_with_full_rank_code_is_accepted() -> None:
    register = QubitRegister(qubit_ids=tuple(f"q{i}" for i in range(32)))
    generators = tuple(
        _pauli(
            register,
            tuple(int(index == qubit) for index in range(32)),
            (0,) * 32,
        )
        for qubit in range(32)
    )
    value = stabilizer_code_compute(
        ExactStabilizerGroup(register=register, generators=generators), (1,) * 32
    )
    assert value.logical_qubits == 0
    assert value.group.generators == generators


def test_dependent_group_with_inconsistent_character_is_rejected() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    z = _pauli(register, (0,), (1,))
    # A forged value can bypass the structural validator. The operation must
    # establish generator independence before interpreting the character.
    dependent_group = ExactStabilizerGroup.model_construct(
        qubit_register=register,
        generators=(z, z),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        stabilizer_code_compute(dependent_group, (1, -1))
    assert (
        exc_info.value.errors()[0]["type"]
        == "quantum.stabilizer.code.group_not_independent"
    )
