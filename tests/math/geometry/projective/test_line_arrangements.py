"""Independent incidence and representability checks for projective lines."""

import json
from itertools import combinations
from math import comb

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.geometry.projective._arrangements import (
    compute_projective_line_flats,
)
from jacobian.math.geometry.projective._models import ProjectiveLineArrangementRequest
from jacobian.math.geometry.projective.values import RationalProjectiveLine


def _q(n: int, d: int = 1) -> CanonicalRational:
    return CanonicalRational(num=n, den=d)


def _line(
    label: str, a: CanonicalRational, b: CanonicalRational, c: CanonicalRational
) -> RationalProjectiveLine:
    return RationalProjectiveLine(label=label, coefficients=(a, b, c))


def test_flat_partition_recovers_exactly_the_incident_lines() -> None:
    lines = tuple(
        _line(str(i), _q(a), _q(b), _q(c))
        for i, (a, b, c) in enumerate(
            ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1), (1, -1, 1))
        )
    )
    for size in range(2, len(lines) + 1):
        for group in combinations(lines, size):
            result = compute_projective_line_flats(
                ProjectiveLineArrangementRequest(lines=group)
            )
            assert (
                type(result).model_validate_json(result.model_dump_json(), strict=True)
                == result
            )
            assert sum(comb(row.multiplicity, 2) for row in result.flats) == comb(
                size, 2
            )
            for row in result.flats:
                assert row.incident_labels == tuple(
                    line.label
                    for line in group
                    if sum(
                        q.num * x
                        for q, x in zip(
                            line.coefficients, row.point.coordinates, strict=True
                        )
                    )
                    == 0
                )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("nonincident", "arrangement_incidence"),
        ("incomplete", "arrangement_pairs"),
        ("duplicate_line", "arrangement_lines"),
        ("scaled_point", "primitive_triple"),
        ("omitted_histogram", "arrangement_summary"),
        ("duplicate_point", "arrangement_points"),
    ],
)
def test_serialized_flats_must_partition_the_line_pairs(
    change: str, reason: str
) -> None:
    lines = tuple(
        _line(
            label, _q(int(label == "x")), _q(int(label == "y")), _q(int(label == "z"))
        )
        for label in "xyz"
    )
    result = compute_projective_line_flats(
        ProjectiveLineArrangementRequest(lines=lines)
    )
    payload = result.model_dump(mode="json")
    flats = payload["flats"]
    match change:
        case "nonincident":
            flats[0]["incident_labels"] = ["x", "z"]
        case "incomplete":
            flats.pop()
            payload["multiplicity_histogram"][0]["flat_count"] -= 1
            payload["pair_count_total"] -= 1
        case "duplicate_line":
            payload["normalized_lines"][1]["coefficients"] = payload[
                "normalized_lines"
            ][0]["coefficients"]
        case "scaled_point":
            flats[0]["point"]["coordinates"] = [
                str(2 * int(c)) for c in flats[0]["point"]["coordinates"]
            ]
        case "duplicate_point":
            flats[1] = flats[0]
        case "omitted_histogram":
            payload["multiplicity_histogram"] = []
    with pytest.raises(ValidationError) as exc:
        type(result).model_validate_json(json.dumps(payload), strict=True)
    assert exc.value.errors()[0]["type"] == "geometry." + reason


@pytest.mark.parametrize("exp", [16_383, 16_384])
@pytest.mark.parametrize("intersection", [False, True])
def test_exact_coordinate_limit_after_normalization(
    exp: int, intersection: bool
) -> None:
    n = 10**exp
    lines = (
        (_line("a", _q(n), _q(1), _q(0)), _line("b", _q(0), _q(n), _q(1)))
        if intersection
        else (_line("a", _q(1, n), _q(n), _q(1)), _line("b", _q(1), _q(0), _q(0)))
    )
    request = ProjectiveLineArrangementRequest(lines=lines)
    if exp == 16_383:
        result = compute_projective_line_flats(request)
        assert (
            type(result).model_validate_json(result.model_dump_json(), strict=True)
            == result
        )
    else:
        with pytest.raises(OperationResourceAdmissionError):
            compute_projective_line_flats(request)
    scaled = ProjectiveLineArrangementRequest(
        lines=(_line("a", _q(n), _q(n), _q(0)), _line("b", _q(0), _q(1), _q(1)))
    )
    result = compute_projective_line_flats(scaled)
    assert result.normalized_lines[0].coefficients.coordinates == (1, 1, 0)
