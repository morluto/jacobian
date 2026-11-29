from __future__ import annotations

import time
from typing import cast

import pytest
from pydantic import ValidationError, field_serializer, model_validator

from jacobian import dispatch
from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionStage,
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
)
from jacobian._models import StrictModel
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.dispatch import (
    OperationExecutionTimeoutError,
    OperationRequestValidationError,
    execute_operation,
    invoke_operation,
)
from jacobian.math.finite_fields import (
    element,
    finite_field,
    finite_polynomial,
    finite_polynomial_map,
)
from jacobian.math.finite_fields._models import FiniteMapTableRequest
from jacobian.math.graphs.values import SimpleUndirectedGraph


class _Request(StrictModel):
    value: int


class _Result(StrictModel):
    value: int


class _TimedResult(_Result):
    @field_serializer("value")
    def serialize_value(self, value: int) -> int:
        time.monotonic()
        return value


class _EnvelopeRequest(StrictModel):
    value: int

    @model_validator(mode="after")
    def require_request_envelope(self) -> _EnvelopeRequest:
        assert current_request_execution() is not None
        return self


class _ParsingCheckpointRequest(StrictModel):
    """A request whose validator reaches a shared admission checkpoint."""

    value: int

    @model_validator(mode="after")
    def require_admission(self) -> _ParsingCheckpointRequest:
        request_checkpoint("during shared request validation")
        return self


class _ParsingCheckpointOperation:
    operation_id = "test.parsing-checkpoint"
    request_type = _ParsingCheckpointRequest

    @staticmethod
    def run(request: StrictModel) -> StrictModel:
        assert isinstance(request, _ParsingCheckpointRequest)
        return _Result(value=request.value)


class _CatalogWithParsingCheckpoint:
    @staticmethod
    def _binding(operation_id: str) -> _ParsingCheckpointOperation:
        del operation_id
        return _ParsingCheckpointOperation()


class _EnvelopeResult(_Result):
    @field_serializer("value")
    def serialize_value(self, value: int) -> int:
        time.monotonic()
        return value


class _EnvelopeOperation:
    operation_id = "test.request-envelope"
    request_type = _EnvelopeRequest

    @staticmethod
    def run(request: StrictModel) -> StrictModel:
        assert isinstance(request, _EnvelopeRequest)
        execution = current_request_execution()
        assert execution is not None
        bind_request_deadline(execution.started_at + 2)
        return _EnvelopeResult(value=request.value)


class _CatalogWithRequestEnvelope:
    @staticmethod
    def _binding(operation_id: str) -> _EnvelopeOperation:
        del operation_id
        return _EnvelopeOperation()


class _InvalidResultOperation:
    operation_id = "test.invalid-result"
    request_type = _Request

    @staticmethod
    def run(request: StrictModel) -> StrictModel:
        del request
        return _Result.model_validate({"value": "not-an-integer"})


class _CatalogWithInvalidResult:
    @staticmethod
    def _binding(operation_id: str) -> _InvalidResultOperation:
        del operation_id
        return _InvalidResultOperation()


class _TimedResultOperation:
    operation_id = "test.timed-result"
    request_type = _Request

    @staticmethod
    def run(request: StrictModel) -> StrictModel:
        assert isinstance(request, _Request)
        return _TimedResult(value=request.value)


class _CatalogWithTimedResult:
    @staticmethod
    def _binding(operation_id: str) -> _TimedResultOperation:
        del operation_id
        return _TimedResultOperation()


def test_invoke_operation_runs_determinant_directly() -> None:
    catalog = Catalog.open()
    result = invoke_operation(
        "matrix.determinant.compute",
        {
            "matrix": {
                "domain": "QQ",
                "entries": [
                    [{"num": "1", "den": "1"}, {"num": "2", "den": "1"}],
                    [{"num": "3", "den": "1"}, {"num": "4", "den": "1"}],
                ],
            }
        },
        catalog,
    )
    assert result.output is not None
    assert set(result.output) == {"determinant"}
    assert result.output["determinant"] == {"num": "-2", "den": "1"}


def test_invoke_operation_wraps_den_num_orbit_result() -> None:
    """Vertex labels spelling the canonical rational keys must still wrap."""

    result = invoke_operation(
        "graph.symmetry.generator_orbits.compute",
        {
            "graph": {
                "graph": {"vertices": ["den", "num"], "edges": [["den", "num"]]},
            },
            "generators": [
                {
                    "generator_id": "identity",
                    "mapping": [["den", "den"], ["num", "num"]],
                }
            ],
        },
        Catalog.open(),
    )
    assert result.operation_id == "graph.symmetry.generator_orbits.compute"
    assert result.output["vertex_orbit_count"] == 2
    assert result.output["edge_orbit_count"] == 1


def test_invoke_operation_reports_unknown_id() -> None:
    catalog = Catalog.open()
    with pytest.raises(ValueError, match="unknown operation"):
        invoke_operation(
            "graph.construct.explicit",
            {"vertices": ["a"], "edges": []},
            catalog,
        )


def test_dispatch_distinguishes_request_and_result_validation() -> None:
    catalog = _CatalogWithInvalidResult()
    with pytest.raises(OperationRequestValidationError):
        invoke_operation("test.invalid-result", {"value": "bad"}, catalog)  # type: ignore[arg-type]
    with pytest.raises(ValidationError) as error:
        invoke_operation("test.invalid-result", {"value": 1}, catalog)  # type: ignore[arg-type]
    assert error.value.errors()[0]["type"] == "int_parsing"
    assert "Input should be a valid integer" in error.value.errors()[0]["msg"]


def test_dispatch_projects_owner_admission_as_an_invalid_request() -> None:
    with pytest.raises(OperationDomainValidationError) as error:
        invoke_operation(
            "topology.simplicial_complex.barycentric_subdivision.compute",
            {
                "complex": {
                    "vertices": list("abcdef"),
                    "facets": [list("abcdef")],
                }
            },
            Catalog.open(),
        )

    assert error.value.errors() == (
        {
            "loc": ("complex",),
            "type": "topology.require_barycentric_work_bounds_1",
            "msg": "barycentric subdivision requires at most 31 faces; "
            "input would produce more than 128 subdivision facets",
        },
    )


def test_dispatch_projects_finite_map_work_admission_as_an_invalid_request() -> None:
    presentation = finite_field(2, (1, 1, 0, 1, 1, 0, 0, 0, 1))
    one = element(presentation, (1,) + (0,) * 7)
    request = FiniteMapTableRequest(
        polynomial_map=finite_polynomial_map(
            finite_polynomial(presentation, (one,) * 512)
        )
    )

    with pytest.raises(OperationDomainValidationError) as error:
        invoke_operation(
            "finite_field.polynomial_map.table.compute",
            request.model_dump(mode="json"),
            Catalog.open(),
        )

    assert error.value.errors() == (
        {
            "loc": ("polynomial_map",),
            "type": "finite_field.finite_map_exceeds_operation_work_budget",
            "msg": "finite map exceeds the operation work budget",
        },
    )


def test_dispatch_returns_large_triangle_profile_when_work_fits() -> None:
    vertices = tuple(f"{index:03d}" + "x" * 61 for index in range(100))
    graph = SimpleUndirectedGraph(
        vertices=vertices,
        edges=tuple(
            (vertices[left], vertices[right])
            for left in range(len(vertices))
            for right in range(left + 1, len(vertices))
        ),
    )

    result = invoke_operation(
        "graph.triangle_profile.compute",
        {"graph": graph.model_dump(mode="json")},
        Catalog.open(),
    )
    assert result.output["triangle_count"] == 161_700


def test_dispatch_classifies_noncanonical_json_as_request_validation() -> None:
    catalog = _CatalogWithInvalidResult()

    with pytest.raises(OperationRequestValidationError) as error:
        invoke_operation("test.invalid-result", {"value": 1.5}, catalog)  # type: ignore[arg-type]

    assert error.value.errors()[0]["type"] == "canonicalization_error"


@pytest.mark.parametrize("value", [-7, 0, 42])
def test_public_dispatch_projector_preserves_typed_results(value: int) -> None:
    assert "project_operation_result" in dispatch.__all__
    result = dispatch.project_operation_result(
        "test.projection", _Result(value=value), time.monotonic()
    )

    assert result.operation_id == "test.projection"
    assert result.output == {"value": value}


def test_runtime_includes_canonical_result_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((1.0, 1.1, 1.2))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))

    result = invoke_operation(
        "test.timed-result", {"value": 7}, cast(Catalog, _CatalogWithTimedResult())
    )

    assert result.output == {"value": 7}
    assert result.runtime_ms == 200


def test_dispatch_deadline_covers_parsing_execution_and_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((100.0, 101.0, 103.0, 103.0, 103.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))

    with pytest.raises(OperationExecutionTimeoutError, match="after result projection"):
        invoke_operation(
            "test.request-envelope",
            {"value": 7},
            cast(Catalog, _CatalogWithRequestEnvelope()),
        )


def test_owner_deadline_does_not_replace_the_request_envelope() -> None:
    from jacobian._execution import request_execution

    with request_execution(time.monotonic()):
        envelope = current_request_execution()
        assert envelope is not None
        bind_request_deadline(envelope.started_at + 2)
        assert current_request_execution() is envelope
        assert envelope.deadline == envelope.started_at + 2


def test_shared_execution_rejects_cancellation_before_parsing() -> None:
    class Cancelled:
        @staticmethod
        def is_set() -> bool:
            return True

    with pytest.raises(OperationExecutionCancelledError, match="before parsing"):
        execute_operation(
            "test.invalid-result",
            {"value": 1},
            cast(Catalog, _CatalogWithInvalidResult()),
            projector=lambda _operation_id, result, _started: result,
            cancellation_signal=Cancelled(),
        )


def test_shared_execution_reports_cancellation_observed_after_parsing() -> None:
    class CancelledAfterParsing:
        checks = 0

        @classmethod
        def is_set(cls) -> bool:
            cls.checks += 1
            return cls.checks == 2

    with pytest.raises(OperationExecutionCancelledError) as error:
        execute_operation(
            "test.invalid-result",
            {"value": 1},
            cast(Catalog, _CatalogWithInvalidResult()),
            projector=lambda _operation_id, result, _started: result,
            cancellation_signal=CancelledAfterParsing(),
        )

    assert error.value.stage is OperationExecutionStage.REQUEST_PARSING


def test_validation_checkpoint_reports_request_parsing_stage() -> None:
    """A shared admission checkpoint inside a validator owns the parsing phase."""

    class CancelAfterBeforeParsing:
        checks = 0

        @classmethod
        def is_set(cls) -> bool:
            cls.checks += 1
            return cls.checks > 1

    with pytest.raises(OperationExecutionCancelledError) as error:
        execute_operation(
            "test.parsing-checkpoint",
            {"value": 1},
            cast(Catalog, _CatalogWithParsingCheckpoint()),
            projector=lambda _operation_id, result, _started: result,
            cancellation_signal=CancelAfterBeforeParsing(),
        )

    assert error.value.stage is OperationExecutionStage.REQUEST_PARSING


def test_shared_execution_checks_deadline_after_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((100.0, 101.0, 101.0, 103.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))

    with pytest.raises(OperationExecutionTimeoutError, match="after result projection"):
        execute_operation(
            "test.request-envelope",
            {"value": 7},
            cast(Catalog, _CatalogWithRequestEnvelope()),
            projector=lambda _operation_id, result, _started: result.model_dump(
                mode="json"
            ),
        )
