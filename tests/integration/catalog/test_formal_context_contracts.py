"""Public-dispatch coverage for formal-context operation contracts."""

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import OperationRequestValidationError, invoke_operation


@pytest.mark.parametrize(
    ("operation", "side"),
    [
        ("attributes.derivation", "ATTRIBUTE"),
        ("concept.from_attributes", "ATTRIBUTE"),
        ("objects.derivation", "OBJECT"),
    ],
)
def test_public_subset_boundary_uses_the_selected_axis(
    operation: str, side: str
) -> None:
    # Index 1 exists only on the opposite axis.
    context = (
        {"objects": ["o0", "o1"], "attributes": ["a0"], "incidence": [[0, 0], [1, 0]]}
        if side == "ATTRIBUTE"
        else {
            "objects": ["o0"],
            "attributes": ["a0", "a1"],
            "incidence": [[0, 0], [0, 1]],
        }
    )
    catalog = Catalog.open()
    operation_id = f"formal_context.{operation}.compute"
    result = invoke_operation(
        operation_id, {"context": context, "subset": [0]}, catalog
    )
    assert result.output["side"] == side
    assert result.output["subset"]["indices"] == [0]
    with pytest.raises(OperationRequestValidationError) as error:
        invoke_operation(operation_id, {"context": context, "subset": [1]}, catalog)
    assert (
        error.value.errors()[0]["type"]
        == "formal_concept_analysis.subset_index_out_of_range"
    )


def test_public_duquenne_guigues_basis_retains_complete_closure_matrix() -> None:
    public_result = invoke_operation(
        "formal_context.duquenne_guigues_basis.compute",
        {
            "context": {
                "objects": ["g0", "g1"],
                "attributes": ["always", "sometimes"],
                "incidence": [[0, 0], [1, 0]],
            }
        },
        Catalog.open(),
    )

    output = public_result.output
    assert output["source_attribute_indices"] == [0, 1]
    assert output["closure_matrix"] == [
        {"candidate_state": 0, "subset": [], "closure": [0]},
        {"candidate_state": 1, "subset": [0], "closure": [0]},
        {"candidate_state": 2, "subset": [1], "closure": [0, 1]},
        {"candidate_state": 3, "subset": [0, 1], "closure": [0, 1]},
    ]
    assert output["pseudo_intents"] == [
        {
            "candidate_state": 0,
            "premise": [],
            "closure": [0],
            "basis_implication_index": 0,
        }
    ]
