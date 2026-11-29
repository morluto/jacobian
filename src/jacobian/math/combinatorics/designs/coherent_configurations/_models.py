"""Wire contracts for exact coherent-configuration analysis."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.math.combinatorics.designs.coherent_configurations.values import (
    MAX_COHERENT_CONFIGURATION_POINTS,
    MAX_COHERENT_CONFIGURATION_RELATIONS,
    CoherentConfigurationInput,
    PointLabel,
    RelationId,
)

PointPair = tuple[PointLabel, PointLabel]


class CoherentConfigurationAnalyzeRequest(StrictModel):
    """Analyze one complete bounded ordered-pair relation partition."""

    configuration: CoherentConfigurationInput


class Fiber(StrictModel):
    """One diagonal fibre, bound to its diagonal relation."""

    relation_id: RelationId
    points: tuple[PointLabel, ...] = Field(min_length=1)


class TransposeRelation(StrictModel):
    """The declared relation equal to the transpose of one source relation."""

    relation_id: RelationId
    transpose_relation_id: RelationId


class IntersectionNumber(StrictModel):
    """One exact coefficient ``p_ij^k`` in the relation basis."""

    left_relation_id: RelationId
    right_relation_id: RelationId
    target_relation_id: RelationId
    value: int = Field(ge=0)


class DiagonalRelationMixedObstruction(StrictModel):
    kind: Literal["DIAGONAL_RELATION_MIXED"] = "DIAGONAL_RELATION_MIXED"
    relation_id: RelationId
    first_pair: PointPair
    second_pair: PointPair


class TransposeRelationMismatchObstruction(StrictModel):
    kind: Literal["TRANSPOSE_RELATION_MISMATCH"] = "TRANSPOSE_RELATION_MISMATCH"
    relation_id: RelationId
    transpose_relation_id: RelationId
    first_pair: PointPair


class NonconstantIntersectionNumberObstruction(StrictModel):
    kind: Literal["NONCONSTANT_INTERSECTION_NUMBER"] = "NONCONSTANT_INTERSECTION_NUMBER"
    left_relation_id: RelationId
    right_relation_id: RelationId
    target_relation_id: RelationId
    first_pair: PointPair
    second_pair: PointPair
    first_count: int = Field(ge=0)
    second_count: int = Field(ge=0)


CoherenceObstruction = Annotated[
    DiagonalRelationMixedObstruction
    | TransposeRelationMismatchObstruction
    | NonconstantIntersectionNumberObstruction,
    Field(discriminator="kind"),
]


def _witness_refutes(
    source: CoherentConfigurationInput, obstruction: CoherenceObstruction
) -> bool:
    """Check the stated obstruction on its named pairs without searching for another."""
    indices = {point: i for i, point in enumerate(source.points)}

    def cell(pair: PointPair) -> tuple[int, int]:
        return indices[pair[0]], indices[pair[1]]

    matrix = source.relation_matrix
    try:
        x, y = cell(obstruction.first_pair)
        if isinstance(obstruction, TransposeRelationMismatchObstruction):
            r, partner = obstruction.relation_id, obstruction.transpose_relation_id
            # A candidate transpose must contain at least one transposed r-cell;
            # the named mismatch then excludes that only possible partner.
            return (matrix[y][x] == r) != (matrix[x][y] == partner) and any(
                label == r and matrix[j][i] == partner
                for i, row in enumerate(matrix)
                for j, label in enumerate(row)
            )
        u, v = cell(obstruction.second_pair)
        if isinstance(obstruction, DiagonalRelationMixedObstruction):
            return (x == y) != (u == v) and matrix[x][y] == matrix[u][
                v
            ] == obstruction.relation_id
        if (
            matrix[x][y] != obstruction.target_relation_id
            or matrix[u][v] != obstruction.target_relation_id
            or obstruction.first_count == obstruction.second_count
        ):
            return False

        def count(a: int, b: int) -> int:
            return sum(
                matrix[a][m] == obstruction.left_relation_id
                and matrix[m][b] == obstruction.right_relation_id
                for m in range(len(matrix))
            )

        return (obstruction.first_count, obstruction.second_count) == (
            count(x, y),
            count(u, v),
        )
    except KeyError:
        return False


class CoherentConfigurationAnalyzeResult(StrictModel):
    """One structural exact coherence conclusion and its declared derivation."""

    configuration: CoherentConfigurationInput
    status: Literal["COHERENT_CONFIGURATION", "NOT_COHERENT"]
    coherent_configuration: CoherentConfigurationInput | None = None
    fibers: tuple[Fiber, ...] = Field(max_length=MAX_COHERENT_CONFIGURATION_POINTS)
    transpose_map: tuple[TransposeRelation, ...] = Field(
        max_length=MAX_COHERENT_CONFIGURATION_RELATIONS
    )
    intersection_numbers: tuple[IntersectionNumber, ...] = Field(
        max_length=MAX_COHERENT_CONFIGURATION_RELATIONS**3
    )
    obstruction: CoherenceObstruction | None = None

    @model_validator(mode="after")
    def require_result_shape(self) -> Self:
        """Check bounded internal consistency without replaying the kernel."""

        relation_ids = set(self.configuration.relation_ids)
        points = set(self.configuration.points)
        relation_count = len(relation_ids)
        if self.status == "NOT_COHERENT":
            if (
                self.coherent_configuration is not None
                or self.fibers
                or self.transpose_map
                or self.intersection_numbers
                or self.obstruction is None
            ):
                raise PydanticCustomError(
                    "coherent_configuration.result_shape",
                    "a non-coherent result must carry exactly one obstruction",
                )
            if not _witness_refutes(self.configuration, self.obstruction):
                raise PydanticCustomError(
                    "coherent_configuration.invalid_obstruction",
                    "obstruction must exhibit the stated failure on the source matrix",
                )
            return self
        if (
            self.coherent_configuration is None
            or self.coherent_configuration != self.configuration
            or self.obstruction is not None
        ):
            raise PydanticCustomError(
                "coherent_configuration.result_shape",
                "a coherent result must carry its source configuration and no obstruction",
            )
        if (
            len(self.transpose_map) != relation_count
            or len(self.intersection_numbers) != relation_count**3
        ):
            raise PydanticCustomError(
                "coherent_configuration.result_shape",
                "a coherent result must contain its complete relation-derived shapes",
            )
        if {entry.relation_id for entry in self.transpose_map} != relation_ids or any(
            entry.transpose_relation_id not in relation_ids
            for entry in self.transpose_map
        ):
            raise PydanticCustomError(
                "coherent_configuration.result_transpose_map",
                "transpose-map relation identifiers must belong to the source",
            )
        intersection_keys = {
            (entry.left_relation_id, entry.right_relation_id, entry.target_relation_id)
            for entry in self.intersection_numbers
        }
        if len(intersection_keys) != relation_count**3 or any(
            set(key) - relation_ids for key in intersection_keys
        ):
            raise PydanticCustomError(
                "coherent_configuration.result_intersection_numbers",
                "intersection-number relation triples must be the source cube",
            )
        matrix = self.configuration.relation_matrix
        diagonal: dict[str, list[str]] = {}
        for i, point in enumerate(self.configuration.points):
            diagonal.setdefault(matrix[i][i], []).append(point)
        if len(self.fibers) != len(diagonal) or {
            f.relation_id: f.points for f in self.fibers
        } != {r: tuple(xs) for r, xs in diagonal.items()}:
            raise PydanticCustomError(
                "coherent_configuration.result_fibers",
                "fibers must partition the diagonal of the source",
            )
        partners = {
            entry.relation_id: entry.transpose_relation_id
            for entry in self.transpose_map
        }
        for i, row in enumerate(matrix):
            for j, r in enumerate(row):
                if (i != j and r in diagonal) or matrix[j][i] != partners[r]:
                    raise PydanticCustomError(
                        "coherent_configuration.result_relation_partition",
                        "source cells must respect the diagonal fibers and transpose map",
                    )
        if any(entry.value > len(points) for entry in self.intersection_numbers):
            raise PydanticCustomError(
                "coherent_configuration.result_intersection_numbers",
                "intersection counts cannot exceed the number of points",
            )
        return self


__all__ = [
    "CoherenceObstruction",
    "CoherentConfigurationAnalyzeRequest",
    "CoherentConfigurationAnalyzeResult",
    "DiagonalRelationMixedObstruction",
    "Fiber",
    "IntersectionNumber",
    "NonconstantIntersectionNumberObstruction",
    "TransposeRelation",
    "TransposeRelationMismatchObstruction",
]
