"""The two outcomes of checking a finite table presentation."""

from itertools import product

import pytest
from pydantic import ValidationError

from jacobian.math.topology.simplicial_sets import (
    SimplicialSetTablesResult,
    from_tables,
)
from jacobian.math.topology.simplicial_sets.standard import standard_simplex


def test_every_degree_one_table_on_two_indices_has_the_first_obstruction_or_a_set() -> (
    None
):
    levels = (("v", "w"), ("a", "b"))
    maps = tuple(product(range(2), repeat=2))
    for first, second, degeneracy in product(maps, repeat=3):
        result = from_tables(1, levels, ((first, second),), ((degeneracy,),))
        failures = [
            (i, vertex)
            for i, face in enumerate((first, second))
            for vertex in range(2)
            if face[degeneracy[vertex]] != vertex
        ]
        if failures:
            face_index, vertex = failures[0]
            assert (
                result.status == "NOT_A_SIMPLICIAL_SET"
                and result.simplicial_set is None
            )
            obstruction = result.obstruction
            assert obstruction is not None and obstruction.row == vertex
            assert (obstruction.identity_family, obstruction.degree) == (
                "FACE_DEGENERACY",
                0,
            )
            assert result.checked_identities == face_index
            face = (first, second)[face_index]
            assert obstruction.left_row == tuple(face[edge] for edge in degeneracy)
            assert obstruction.right_row == (0, 1)
        else:
            assert result.status == "SIMPLICIAL_SET" and result.obstruction is None
            assert result.simplicial_set is not None
            assert (
                result.simplicial_set.checked_identities
                == result.checked_identities
                == 2
            )
        assert (
            SimplicialSetTablesResult.model_validate_json(result.model_dump_json())
            == result
        )


@pytest.mark.parametrize("degree, expected", tuple(enumerate((0, 2, 12, 33, 69))))
def test_successful_table_count_tracks_the_visible_truncation(
    degree: int, expected: int
) -> None:
    point = standard_simplex(0, degree)
    result = from_tables(degree, point.sets, point.face_maps, point.degeneracy_maps)
    assert result.checked_identities == expected
    for wrong in (expected - 1, expected + 1):
        if wrong < 0:
            continue
        payload = result.model_dump(mode="json")
        payload["checked_identities"] = payload["simplicial_set"][
            "checked_identities"
        ] = wrong
        with pytest.raises(ValidationError) as error:
            SimplicialSetTablesResult.model_validate(payload)
        assert (
            error.value.errors()[0]["type"]
            == "simplicial_set.identity_count_binding_invalid"
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"left_row": [0, 1]},
        {"row": 0},
        {"row": 2},
        {"left_row": [0]},
        {"identity_family": "FACE_FACE"},
        {"degree": 4},
    ],
)
def test_decoded_obstruction_binds_its_map_axis_and_first_difference(
    changes: dict[str, object],
) -> None:
    result = from_tables(1, (("v", "w"), ("a", "b")), (((0, 0), (0, 1)),), (((0, 1),),))
    payload = result.model_dump(mode="json")
    payload["obstruction"].update(changes)
    with pytest.raises(ValidationError) as error:
        SimplicialSetTablesResult.model_validate(payload)
    assert error.value.errors()[0]["type"] in {
        "simplicial_set.identity_count_binding_invalid",
        "simplicial_set.obstruction_row_invalid",
    }
