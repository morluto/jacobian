"""Exact finite truncated simplicial-set kernel."""

from __future__ import annotations

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.topology.simplicial_sets._models import (
    _IDENTITIES_BY_MAX_DEGREE,
    MAX_SIMPLEX_LABEL_LENGTH,
    MAX_SIMPLICES_PER_DEGREE,
    MAX_SIMPLICIAL_SET_DEGREE,
    MAX_TOTAL_SIMPLICES,
    FiniteTruncatedSimplicialSet,
    SimplicialIdentityObstruction,
    SimplicialSetTablesResult,
    _Identity,
)

DegreeSets = tuple[tuple[str, ...], ...]
MapTable = tuple[tuple[tuple[int, ...], ...], ...]

__all__ = ["admit_tables", "from_tables"]


def admit_tables(
    max_degree: int,
    sets: DegreeSets,
    face_maps: MapTable,
    degeneracy_maps: MapTable,
) -> tuple[int, ...]:
    """Shared native+catalog admission; return admitted degree sizes."""
    if type(max_degree) is not int or not 0 <= max_degree <= (
        MAX_SIMPLICIAL_SET_DEGREE
    ):
        raise OperationDomainValidationError(
            location=("max_degree",),
            code="simplicial_set.degree_out_of_bounds",
            message=f"max_degree must be an integer in 0..{MAX_SIMPLICIAL_SET_DEGREE}",
        )
    if not isinstance(sets, tuple) or len(sets) != max_degree + 1:
        raise OperationDomainValidationError(
            location=("sets",),
            code="simplicial_set.degree_coverage_invalid",
            message=f"sets must cover degrees 0..{max_degree} exactly once",
        )
    sizes: list[int] = []
    for degree, level in enumerate(sets):
        if (
            not isinstance(level, tuple)
            or not 0 <= len(level) <= MAX_SIMPLICES_PER_DEGREE
            or any(
                not isinstance(label, str)
                or not 1 <= len(label) <= MAX_SIMPLEX_LABEL_LENGTH
                for label in level
            )
            or len(set(level)) != len(level)
        ):
            raise OperationDomainValidationError(
                location=("sets", degree),
                code="simplicial_set.degree_set_invalid",
                message=(
                    f"degree-{degree} labels must be unique nonempty strings "
                    f"of at most {MAX_SIMPLEX_LABEL_LENGTH} characters"
                ),
            )
        sizes.append(len(level))
    if sum(sizes) > MAX_TOTAL_SIMPLICES:
        raise OperationResourceAdmissionError(
            location=("sets",),
            code="simplicial_set.total_simplex_budget_exceeded",
            message=(
                f"{sum(sizes)} simplices exceed the {MAX_TOTAL_SIMPLICES}-cell bound"
            ),
        )
    _admit_index_table(face_maps, tuple(sizes), kind="face")
    _admit_index_table(degeneracy_maps, tuple(sizes), kind="degeneracy")
    return tuple(sizes)


def _admit_index_table(table: MapTable, sizes: tuple[int, ...], *, kind: str) -> None:
    expected_levels = len(sizes) - 1
    label = "face_maps" if kind == "face" else "degeneracy_maps"
    if not isinstance(table, tuple) or len(table) != expected_levels:
        raise OperationDomainValidationError(
            location=(label,),
            code=f"simplicial_set.{kind}_table_degree_mismatch",
            message=f"{label} must provide one entry per covered degree",
        )
    for level_index, level in enumerate(table):
        degree = level_index + 1 if kind == "face" else level_index
        target_degree = degree - 1 if kind == "face" else degree + 1
        if not isinstance(level, tuple) or len(level) != degree + 1:
            raise OperationDomainValidationError(
                location=(label, level_index),
                code=f"simplicial_set.{kind}_map_count_mismatch",
                message=f"degree {degree} must carry exactly {degree + 1} maps",
            )
        for map_index, row in enumerate(level):
            if (
                not isinstance(row, tuple)
                or len(row) != sizes[degree]
                or any(
                    type(target) is not int or not 0 <= target < sizes[target_degree]
                    for target in row
                )
            ):
                raise OperationDomainValidationError(
                    location=(label, level_index, map_index),
                    code=f"simplicial_set.{kind}_map_axis_invalid",
                    message=(
                        f"map {map_index} in degree {degree} must send every "
                        f"simplex to a degree-{target_degree} index"
                    ),
                )


def _compose(first: tuple[int, ...], second: tuple[int, ...]) -> tuple[int, ...]:
    """Index row of ``second ∘ first`` for finite index maps."""
    return tuple(second[source] for source in first)


def from_tables(
    max_degree: int,
    sets: DegreeSets,
    face_maps: MapTable,
    degeneracy_maps: MapTable,
) -> SimplicialSetTablesResult:
    """Check every simplicial identity in degrees <= N for finite tables."""
    sizes = admit_tables(max_degree, sets, face_maps, degeneracy_maps)
    return _from_admitted_tables(max_degree, sets, face_maps, degeneracy_maps, sizes)


def _from_admitted_tables(
    max_degree: int,
    sets: DegreeSets,
    face_maps: MapTable,
    degeneracy_maps: MapTable,
    sizes: tuple[int, ...],
) -> SimplicialSetTablesResult:
    """Check identities after ``admit_tables`` validated the exact axes."""
    identities = _IDENTITIES_BY_MAX_DEGREE[max_degree]
    for checked, identity in enumerate(identities):
        left, right, left_description, right_description = _identity_rows(
            identity, face_maps, degeneracy_maps, sizes
        )
        if left != right:
            first = next(
                i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b
            )
            family, degree, _, _ = identity
            return SimplicialSetTablesResult._from_kernel(
                status="NOT_A_SIMPLICIAL_SET",
                simplicial_set=None,
                checked_identities=checked,
                obstruction=SimplicialIdentityObstruction.model_construct(
                    identity_family=family,
                    degree=degree,
                    left_description=left_description,
                    right_description=right_description,
                    row=first,
                    left_row=left,
                    right_row=right,
                ),
            )
    simplicial_set = FiniteTruncatedSimplicialSet._from_kernel(
        max_degree=max_degree,
        sets=sets,
        face_maps=face_maps,
        degeneracy_maps=degeneracy_maps,
        total_simplices=sum(sizes),
        checked_identities=len(identities),
    )
    return SimplicialSetTablesResult._from_kernel(
        status="SIMPLICIAL_SET",
        simplicial_set=simplicial_set,
        checked_identities=len(identities),
        obstruction=None,
    )


def _identity_rows(
    identity: _Identity, faces: MapTable, degeneracies: MapTable, sizes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], str, str]:
    family, degree, outer, inner = identity
    if family == "FACE_FACE":
        return (
            _compose(faces[degree - 1][outer], faces[degree - 2][inner]),
            _compose(faces[degree - 1][inner], faces[degree - 2][outer - 1]),
            f"d_{inner} d_{outer}",
            f"d_{outer - 1} d_{inner}",
        )
    if family == "DEGENERACY_DEGENERACY":
        return (
            _compose(degeneracies[degree][outer], degeneracies[degree + 1][inner]),
            _compose(degeneracies[degree][inner], degeneracies[degree + 1][outer + 1]),
            f"s_{inner} s_{outer}",
            f"s_{outer + 1} s_{inner}",
        )
    left = _compose(degeneracies[degree][inner], faces[degree][outer])
    if outer in (inner, inner + 1):
        right = tuple(range(sizes[degree]))
        right_description = "id"
    elif outer < inner:
        right = _compose(faces[degree - 1][outer], degeneracies[degree - 1][inner - 1])
        right_description = f"s_{inner - 1} d_{outer}"
    else:
        right = _compose(faces[degree - 1][outer - 1], degeneracies[degree - 1][inner])
        right_description = f"s_{inner} d_{outer - 1}"
    return left, right, f"d_{outer} s_{inner}", right_description
