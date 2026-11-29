"""Exact native analysis of complete finite pair partitions."""

from __future__ import annotations

from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError

from ._bounds import CoherentConfigurationAdmissionError, require_analysis_admission
from ._models import (
    CoherenceObstruction,
    CoherentConfigurationAnalyzeResult,
    DiagonalRelationMixedObstruction,
    Fiber,
    IntersectionNumber,
    NonconstantIntersectionNumberObstruction,
    TransposeRelation,
    TransposeRelationMismatchObstruction,
)
from .values import (
    CoherentConfigurationInput,
)


def _relation_cells(
    source: CoherentConfigurationInput,
) -> dict[str, tuple[tuple[int, int], ...]]:
    cells: dict[str, list[tuple[int, int]]] = {
        relation_id: [] for relation_id in source.relation_ids
    }
    for left, row in enumerate(source.relation_matrix):
        for right, relation_id in enumerate(row):
            cells[relation_id].append((left, right))
    return {relation_id: tuple(value) for relation_id, value in cells.items()}


def _fiber_data(
    source: CoherentConfigurationInput,
    cells: dict[str, tuple[tuple[int, int], ...]],
) -> tuple[Fiber, ...] | DiagonalRelationMixedObstruction:
    fibres: list[Fiber] = []
    for relation_id in source.relation_ids:
        relation_cells = cells[relation_id]
        diagonal = tuple(left for left, right in relation_cells if left == right)
        if not diagonal:
            continue
        off_diagonal = next(
            ((left, right) for left, right in relation_cells if left != right), None
        )
        if off_diagonal is not None:
            return DiagonalRelationMixedObstruction(
                relation_id=relation_id,
                first_pair=(source.points[diagonal[0]], source.points[diagonal[0]]),
                second_pair=(
                    source.points[off_diagonal[0]],
                    source.points[off_diagonal[1]],
                ),
            )
        fibres.append(
            Fiber(
                relation_id=relation_id,
                points=tuple(source.points[index] for index in diagonal),
            )
        )
    return tuple(fibres)


def _transpose_data(
    source: CoherentConfigurationInput,
    cells: dict[str, tuple[tuple[int, int], ...]],
) -> tuple[TransposeRelation, ...] | TransposeRelationMismatchObstruction:
    transpose_map: list[TransposeRelation] = []
    for relation_id in source.relation_ids:
        relation_cells = cells[relation_id]
        first_left, first_right = relation_cells[0]
        partner = source.relation_matrix[first_right][first_left]
        source_transpose = {(right, left) for left, right in relation_cells}
        partner_cells = set(cells[partner])
        if source_transpose != partner_cells:
            witness = min(source_transpose.symmetric_difference(partner_cells))
            return TransposeRelationMismatchObstruction(
                relation_id=relation_id,
                transpose_relation_id=partner,
                first_pair=(source.points[witness[0]], source.points[witness[1]]),
            )
        transpose_map.append(
            TransposeRelation(
                relation_id=relation_id,
                transpose_relation_id=partner,
            )
        )
    return tuple(transpose_map)


def _intersection_data(
    source: CoherentConfigurationInput,
    cells: dict[str, tuple[tuple[int, int], ...]],
) -> tuple[IntersectionNumber, ...] | NonconstantIntersectionNumberObstruction:
    matrix = source.relation_matrix
    points = source.points
    point_count = len(points)
    entries: list[IntersectionNumber] = []
    for left_relation_id in source.relation_ids:
        for right_relation_id in source.relation_ids:
            for target_relation_id in source.relation_ids:
                target_cells = cells[target_relation_id]
                first_left, first_right = target_cells[0]
                first_count = sum(
                    matrix[first_left][middle] == left_relation_id
                    and matrix[middle][first_right] == right_relation_id
                    for middle in range(point_count)
                )
                for left, right in target_cells[1:]:
                    count = sum(
                        matrix[left][middle] == left_relation_id
                        and matrix[middle][right] == right_relation_id
                        for middle in range(point_count)
                    )
                    if count != first_count:
                        return NonconstantIntersectionNumberObstruction(
                            left_relation_id=left_relation_id,
                            right_relation_id=right_relation_id,
                            target_relation_id=target_relation_id,
                            first_pair=(points[first_left], points[first_right]),
                            second_pair=(points[left], points[right]),
                            first_count=first_count,
                            second_count=count,
                        )
                entries.append(
                    IntersectionNumber(
                        left_relation_id=left_relation_id,
                        right_relation_id=right_relation_id,
                        target_relation_id=target_relation_id,
                        value=first_count,
                    )
                )
    return tuple(entries)


def _noncoherent(
    source: CoherentConfigurationInput, obstruction: CoherenceObstruction
) -> CoherentConfigurationAnalyzeResult:
    return CoherentConfigurationAnalyzeResult.model_construct(
        configuration=source,
        status="NOT_COHERENT",
        fibers=(),
        transpose_map=(),
        intersection_numbers=(),
        obstruction=obstruction,
    )


def analyze_configuration(
    configuration: CoherentConfigurationInput,
) -> CoherentConfigurationAnalyzeResult:
    """Return complete intersection data or the first failed coherence axiom."""
    try:
        configuration = CoherentConfigurationInput.model_validate(
            dict(configuration), strict=True
        )
    except (ValidationError, TypeError, ValueError) as exc:
        raise OperationDomainValidationError(
            location=("configuration",),
            code="coherent_configuration.invalid_partition",
            message="configuration must be a bounded complete relation partition",
        ) from exc
    try:
        require_analysis_admission(configuration)
    except CoherentConfigurationAdmissionError as exc:
        raise OperationDomainValidationError(
            location=("configuration",),
            code="coherent_configuration.analysis_not_admitted",
            message=str(exc),
        ) from exc
    cells = _relation_cells(configuration)
    fibers = _fiber_data(configuration, cells)
    if isinstance(fibers, DiagonalRelationMixedObstruction):
        return _noncoherent(configuration, fibers)
    transpose = _transpose_data(configuration, cells)
    if isinstance(transpose, TransposeRelationMismatchObstruction):
        return _noncoherent(configuration, transpose)
    numbers = _intersection_data(configuration, cells)
    if isinstance(numbers, NonconstantIntersectionNumberObstruction):
        return _noncoherent(configuration, numbers)
    return CoherentConfigurationAnalyzeResult.model_construct(
        configuration=configuration,
        status="COHERENT_CONFIGURATION",
        coherent_configuration=configuration,
        fibers=fibers,
        transpose_map=transpose,
        intersection_numbers=numbers,
    )


def verify_coherent_configuration(claim: CoherentConfigurationAnalyzeResult) -> bool:
    """Verify the complete coherence conclusion against its source table."""

    try:
        if analyze_configuration(claim.configuration) != claim:
            return False
        obstruction = claim.obstruction
        if isinstance(obstruction, NonconstantIntersectionNumberObstruction):
            return (
                type(obstruction.first_count) is int
                and type(obstruction.second_count) is int
            )
        return all(type(entry.value) is int for entry in claim.intersection_numbers)
    except (AttributeError, TypeError, ValueError):
        return False


__all__ = ["analyze_configuration", "verify_coherent_configuration"]
