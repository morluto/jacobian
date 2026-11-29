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
            payload = result.model_dump(mode="json")
            payload["multiplicity_histogram"] = []
            with pytest.raises(ValidationError, match="summaries"):
                type(result).model_validate_json(json.dumps(payload), strict=True)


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
