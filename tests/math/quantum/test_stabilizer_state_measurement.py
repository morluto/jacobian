from __future__ import annotations

import json
from itertools import product

import pytest
import sympy as sp
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.quantum._models import (
    ExactQubitPauli,
    ExactStabilizerGroup,
    PhaseFreeQubitPauli,
    QubitRegister,
    StabilizerCodeValue,
    StabilizerStatePauliMeasurementRequest,
    StabilizerStatePauliMeasurementResult,
)
from jacobian.math.quantum._tools import TOOLS
from jacobian.math.quantum.operations import (
    stabilizer_code_compute,
    stabilizer_state_measure_pauli,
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


def _state(*generators: ExactQubitPauli) -> StabilizerCodeValue:
    register = generators[0].register
    return stabilizer_code_compute(
        ExactStabilizerGroup(register=register, generators=generators),
        (1,) * len(generators),
    )


def _pauli_matrix(pauli: ExactQubitPauli) -> sp.Matrix:
    """Independent exact computational-basis representation of the Pauli."""
    n = len(pauli.register.qubit_ids)
    dimension = 1 << n
    matrix = sp.zeros(dimension, dimension)
    flip_mask = sum(
        bit << (n - index - 1) for index, bit in enumerate(pauli.phase_free.x_bits)
    )
    for basis in range(dimension):
        z_parity = sum(
            bit * ((basis >> (n - index - 1)) & 1)
            for index, bit in enumerate(pauli.phase_free.z_bits)
        )
        matrix[basis ^ flip_mask, basis] = sp.I**pauli.phase * (-1) ** z_parity
    return matrix


def _state_projector(state: StabilizerCodeValue) -> sp.Matrix:
    n = len(state.group.register.qubit_ids)
    identity = sp.eye(1 << n)
    projector = identity
    for generator in state.group.generators:
        projector = projector * (identity + _pauli_matrix(generator)) / 2
    return projector.applyfunc(sp.expand)


def _assert_branch_projectors(
    result: StabilizerStatePauliMeasurementResult,
    source_state: StabilizerCodeValue,
    observable: ExactQubitPauli,
) -> None:
    assert result.status == "UNIFORM_BINARY"
    assert (result.source_state, result.observable) == (source_state, observable)
    source_projector = _state_projector(source_state)
    observable_matrix = _pauli_matrix(observable)
    for sign, branch in ((1, result.positive_branch), (-1, result.negative_branch)):
        assert branch is not None and branch.outcome == sign
        assert (branch.probability_numerator, branch.probability_denominator) == (1, 2)
        spectral_projector = (
            sp.eye(source_projector.rows) + branch.outcome * observable_matrix
        ) / 2
        assert (spectral_projector * source_projector * spectral_projector).applyfunc(
            sp.expand
        ) == sp.Rational(1, 2) * _state_projector(branch.state)


def test_measurement_is_publicly_declared_with_exact_json_result() -> None:
    tool = next(
        item
        for item in TOOLS
        if item.operation_id == "quantum.stabilizer_state.measure_pauli.compute"
    )
    assert tool.request_type is StabilizerStatePauliMeasurementRequest
    register = QubitRegister(qubit_ids=("q0",))
    source = _state(_pauli(register, (0,), (1,)))
    request = StabilizerStatePauliMeasurementRequest(
        state=source,
        observable=_pauli(register, (1,), (0,)),
    )
    result = tool.run(request)
    decoded = StabilizerStatePauliMeasurementResult.model_validate_json(
        result.model_dump_json()
    )
    assert decoded == result
    _assert_branch_projectors(decoded, source, request.observable)


def test_all_signed_one_qubit_measurements_match_spectral_projectors() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    paulis = [
        _pauli(register, (x,), (z,), phase=(x * z + offset) % 4)
        for x, z, offset in product(range(2), range(2), (0, 2))
    ]
    for generator in paulis:
        if generator.phase_free.weight == 0:
            continue
        source = _state(generator)
        projector = _state_projector(source)
        for observable in paulis:
            result = stabilizer_state_measure_pauli(source, observable)
            assert (
                StabilizerStatePauliMeasurementResult.model_validate_json(
                    result.model_dump_json()
                )
                == result
            )
            measured = (_pauli_matrix(observable) * projector).applyfunc(sp.expand)
            if measured == projector or measured == -projector:
                sign = 1 if measured == projector else -1
                assert result.status == "DETERMINISTIC"
                assert (result.source_state, result.observable) == (source, observable)
                assert (
                    result.deterministic_outcome == sign
                    and result.deterministic_state == source
                )
                assert result.relation_phase == (0 if sign == 1 else 2)
                assert result.relation_generator_bits == (
                    int(observable.phase_free.weight != 0),
                )
            else:
                _assert_branch_projectors(result, source, observable)


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("relation_generator_bits", [0]),
        ("relation_phase", 2),
        ("deterministic_outcome", True),
        ("relation_phase", 0.0),
    ],
)
def test_deterministic_wire_relation_rejects_inconsistent_or_inexact_claims(
    field: str,
    wrong: object,
) -> None:
    register = QubitRegister(qubit_ids=("q",))
    z = _pauli(register, (0,), (1,))
    result = stabilizer_state_measure_pauli(_state(z), z)
    payload = result.model_dump(mode="json")
    payload[field] = wrong
    with pytest.raises(ValidationError):
        StabilizerStatePauliMeasurementResult.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize(
    "mutation", ["copied", "spectator", "deterministic", "nonhermitian", "probability"]
)
def test_uniform_wire_branches_are_the_two_projections_of_the_source(
    mutation: str,
) -> None:
    register = QubitRegister(qubit_ids=("q", "spectator"))
    z0 = _pauli(register, (0, 0), (1, 0))
    z1 = _pauli(register, (0, 0), (0, 1))
    x0 = _pauli(register, (1, 0), (0, 0))
    result = stabilizer_state_measure_pauli(_state(z0, z1), x0)
    payload = result.model_dump(mode="json")
    if mutation == "copied":
        payload["negative_branch"]["state"] = payload["positive_branch"]["state"]
    elif mutation == "spectator":
        # Correct sign for the measured qubit, but the untouched |0> became |1>.
        payload["positive_branch"]["state"] = _state(
            x0, _pauli(register, (0, 0), (0, 1), 2)
        ).model_dump(mode="json")
    elif mutation == "deterministic":
        payload["source_state"] = payload["positive_branch"]["state"]
    elif mutation == "nonhermitian":
        payload["observable"]["phase"] = 1
    else:
        payload["positive_branch"]["probability_numerator"] = True
    with pytest.raises(ValidationError):
        StabilizerStatePauliMeasurementResult.model_validate_json(json.dumps(payload))


def test_measurement_on_bell_state_matches_exact_projector_oracle() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    source = _state(
        _pauli(register, (1, 1), (0, 0)),
        _pauli(register, (0, 0), (1, 1)),
    )
    observable = _pauli(register, (0, 0), (1, 0))
    _assert_branch_projectors(
        stabilizer_state_measure_pauli(source, observable), source, observable
    )


def test_measurement_rejects_nonhermitian_observable() -> None:
    register = QubitRegister(qubit_ids=("q0",))
    with pytest.raises(OperationDomainValidationError):
        stabilizer_state_measure_pauli(
            _state(_pauli(register, (0,), (1,))),
            _pauli(register, (1,), (0,), phase=1),
        )


@pytest.mark.parametrize(
    "field,value",
    [("probability_denominator", 3), ("probability_numerator", True), ("outcome", 1.0)],
)
def test_outer_result_admits_only_exact_native_branch_values(
    field: str, value: object
) -> None:
    register = QubitRegister(qubit_ids=("q",))
    result = stabilizer_state_measure_pauli(
        _state(_pauli(register, (0,), (1,))), _pauli(register, (1,), (0,))
    )
    assert result.positive_branch is not None
    branch = result.positive_branch.model_copy(update={field: value})
    with pytest.raises(ValidationError):
        StabilizerStatePauliMeasurementResult(
            status="UNIFORM_BINARY",
            source_state=result.source_state,
            observable=result.observable,
            positive_branch=branch,
            negative_branch=result.negative_branch,
        )


def test_branch_inherits_the_signed_product_of_two_anticommuting_rows() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1"))
    z0 = _pauli(register, (0, 0), (1, 0))
    z1 = _pauli(register, (0, 0), (0, 1), 2)
    xx = _pauli(register, (1, 1), (0, 0))
    source = _state(z0, z1)
    result = stabilizer_state_measure_pauli(source, xx)
    decoded = StabilizerStatePauliMeasurementResult.model_validate_json(
        result.model_dump_json()
    )
    _assert_branch_projectors(decoded, source, xx)
    payload = result.model_dump(mode="json")
    # Both source rows anticommute with XX. Their product -ZZ survives.
    payload["positive_branch"]["state"] = _state(
        xx, _pauli(register, (0, 0), (1, 1))
    ).model_dump(mode="json")
    with pytest.raises(ValidationError) as exc:
        StabilizerStatePauliMeasurementResult.model_validate_json(json.dumps(payload))
    assert exc.value.errors()[0]["type"] == "stabilizer.measurement_uniform_projection"
