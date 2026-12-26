from collections.abc import Mapping
from itertools import permutations
from typing import NoReturn

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import (
    MathTools,
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.gauge import (
    FiniteGroupGaugeEdgeLabel,
    FiniteGroupGaugeField,
    GaugeEdge,
    GaugeLattice,
    GaugePathStep,
    OrientedGaugePath,
    finite_group_gauge_holonomy,
)
from jacobian.math.gauge import finite_group as finite_group_kernel
from jacobian.math.gauge._tools import TOOLS
from jacobian.math.groups._table_models import (
    FiniteGroupTable,
    FiniteGroupTableElement,
    FiniteGroupTableRequest,
)
from jacobian.math.groups._tools import construct_finite_group_table

type Permutation = tuple[int, ...]


def _symmetric_group(size: int = 3) -> tuple[FiniteGroupTable, dict[Permutation, int]]:
    elements = tuple(permutations(range(size)))

    def compose(first: Permutation, second: Permutation) -> Permutation:
        return tuple(second[first[i]] for i in range(size))

    index = {element: i for i, element in enumerate(elements)}
    table = tuple(tuple(index[compose(a, b)] for b in elements) for a in elements)
    identity = index[tuple(range(size))]
    return construct_finite_group_table(
        FiniteGroupTableRequest(multiplication=table, identity=identity)
    ).group, index


def _field(
    group: FiniteGroupTable,
    index: Mapping[Permutation, int],
    labels: tuple[Permutation, ...] = ((1, 2, 0), (1, 0, 2)),
) -> FiniteGroupGaugeField:
    lattice = GaugeLattice(
        vertices=("a", "b", "c"),
        edges=(
            GaugeEdge(edge_id="e1", tail="a", head="b"),
            GaugeEdge(edge_id="e2", tail="b", head="c"),
        ),
    )
    return FiniteGroupGaugeField(
        lattice=lattice,
        group=group,
        edge_values=tuple(
            FiniteGroupGaugeEdgeLabel(
                edge_id=edge,
                value=FiniteGroupTableElement(group=group, index=index[label]),
            )
            for edge, label in zip(("e1", "e2"), labels, strict=True)
        ),
    )


def _loop_field(group: FiniteGroupTable, edge_count: int) -> FiniteGroupGaugeField:
    ids = tuple(f"edge-{i:03}" for i in range(edge_count))
    lattice = GaugeLattice(
        vertices=("v",),
        edges=tuple(GaugeEdge(edge_id=edge_id, tail="v", head="v") for edge_id in ids),
    )
    return FiniteGroupGaugeField(
        lattice=lattice,
        group=group,
        edge_values=tuple(
            FiniteGroupGaugeEdgeLabel(
                edge_id=edge_id,
                value=FiniteGroupTableElement(group=group, index=group.identity),
            )
            for edge_id in ids
        ),
    )


def test_noncommutative_path_order_and_serialization() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    path = OrientedGaugePath(
        steps=(
            GaugePathStep(edge_id="e1", forward=True),
            GaugePathStep(edge_id="e2", forward=True),
        )
    )
    result = finite_group_gauge_holonomy(field, path)
    expected = group.multiplication[index[(1, 2, 0)]][index[(1, 0, 2)]]
    opposite = group.multiplication[index[(1, 0, 2)]][index[(1, 2, 0)]]
    assert expected != opposite
    assert result.holonomy.index == expected
    assert (result.start, result.end) == ("a", "c")
    assert [(c.edge_id, c.forward, c.value) for c in result.contributions] == [
        (label.edge_id, True, label.value) for label in field.edge_values
    ]
    tools: MathTools = TOOLS
    tool = next(
        t
        for t in tools
        if t.operation_id == "lattice_gauge.finite_group.holonomy.compute"
    )
    request = tool.request_type.model_validate(
        {"field": field.model_dump(), "path": path.model_dump()}
    )
    assert tool.run(request) == result
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_backtracking_is_identity_and_reverse_path_inverts_product() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    backtrack = OrientedGaugePath(
        steps=(
            GaugePathStep(edge_id="e1", forward=True),
            GaugePathStep(edge_id="e1", forward=False),
        )
    )
    identity = finite_group_gauge_holonomy(field, backtrack)
    assert identity.holonomy.index == group.identity
    path = OrientedGaugePath(
        steps=(
            GaugePathStep(edge_id="e1", forward=True),
            GaugePathStep(edge_id="e2", forward=True),
        )
    )
    reverse = OrientedGaugePath(
        steps=(
            GaugePathStep(edge_id="e2", forward=False),
            GaugePathStep(edge_id="e1", forward=False),
        )
    )
    forward_value = finite_group_gauge_holonomy(field, path).holonomy.index
    reverse_value = finite_group_gauge_holonomy(field, reverse).holonomy.index
    assert reverse_value == group.inverse[forward_value]


def test_malformed_constructed_group_is_rejected_structurally() -> None:
    group, index = _symmetric_group()
    malformed_group = type(group).model_construct(identity=0, inverse=group.inverse)
    field = _field(group, index)
    malformed_field = FiniteGroupGaugeField.model_construct(
        lattice=field.lattice, group=malformed_group, edge_values=field.edge_values
    )
    path = OrientedGaugePath(steps=(), basepoint="a")
    with pytest.raises(OperationDomainValidationError):
        finite_group_gauge_holonomy(malformed_field, path)


def test_bypass_constructed_nested_carriers_are_rejected_structurally() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    path = OrientedGaugePath(steps=(), basepoint="a")
    malformed_edges = GaugeLattice.model_construct(
        vertices=("a", "b", "c"),
        edges=(
            GaugeEdge.model_construct(edge_id="e1", tail="a"),
            GaugeEdge(edge_id="e2", tail="b", head="c"),
        ),
    )
    malformed_fields = (
        # The reported defect: a lattice that is not a typed gauge lattice must
        # be rejected instead of leaking ``AttributeError`` from ``.vertices``.
        FiniteGroupGaugeField.model_construct(
            lattice=object(), group=group, edge_values=field.edge_values
        ),
        # A typed lattice built with ``model_construct`` can still be missing
        # its nested vertices or edge fields.
        FiniteGroupGaugeField.model_construct(
            lattice=GaugeLattice.model_construct(),
            group=group,
            edge_values=field.edge_values,
        ),
        FiniteGroupGaugeField.model_construct(
            lattice=malformed_edges, group=group, edge_values=field.edge_values
        ),
        FiniteGroupGaugeField.model_construct(lattice=field.lattice, group=group),
        FiniteGroupGaugeField.model_construct(
            lattice=field.lattice, edge_values=field.edge_values
        ),
    )
    for malformed_field in malformed_fields:
        with pytest.raises(OperationDomainValidationError):
            finite_group_gauge_holonomy(malformed_field, path)

    # A bypass-constructed edge value missing its table element must be
    # rejected rather than dereferenced.
    malformed_value = FiniteGroupGaugeEdgeLabel.model_construct(edge_id="e1")
    with pytest.raises(OperationDomainValidationError):
        finite_group_gauge_holonomy(
            FiniteGroupGaugeField.model_construct(
                lattice=field.lattice,
                group=group,
                edge_values=(malformed_value, *field.edge_values[1:]),
            ),
            path,
        )


def test_bypass_constructed_path_steps_are_rejected_structurally() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    malformed_path = OrientedGaugePath.model_construct(
        steps=(GaugePathStep.model_construct(edge_id="e1"),),
        basepoint=None,
    )
    with pytest.raises(OperationDomainValidationError):
        finite_group_gauge_holonomy(field, malformed_path)


def test_noncanonical_edge_label_is_rejected() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    malformed_field = FiniteGroupGaugeField.model_construct(
        lattice=field.lattice,
        group=group,
        edge_values=(object(), *field.edge_values[1:]),
    )
    path = OrientedGaugePath(steps=(), basepoint="a")

    with pytest.raises(OperationDomainValidationError):
        finite_group_gauge_holonomy(malformed_field, path)


def test_mismatched_nonempty_path_basepoint_is_rejected() -> None:
    group, index = _symmetric_group()
    field = _field(group, index)
    path = OrientedGaugePath(
        steps=(GaugePathStep(edge_id="e1", forward=True),), basepoint="c"
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        finite_group_gauge_holonomy(field, path)
    assert (
        exc_info.value.errors()[0]["type"]
        == "lattice_gauge.finite_group.path_basepoint"
    )


def test_edge_parent_substitution_is_rejected() -> None:
    group, index = _symmetric_group()
    other = construct_finite_group_table(
        FiniteGroupTableRequest(
            multiplication=((0, 1, 2), (1, 2, 0), (2, 0, 1)), identity=0
        )
    ).group
    payload = _field(group, index).model_dump()
    payload["group"] = other.model_dump()
    with pytest.raises(ValidationError) as error:
        FiniteGroupGaugeField.model_validate(payload)
    assert error.value.errors()[0]["type"] == "lattice_gauge.finite_group_value_parent"


@pytest.mark.parametrize(("edge_count", "steps"), [(1, 256), (128, 50)])
def test_output_budget_precedes_contributions_and_result(
    monkeypatch: pytest.MonkeyPatch, edge_count: int, steps: int
) -> None:
    group, _ = _symmetric_group(4)
    field = _loop_field(group, edge_count)
    path = OrientedGaugePath(
        steps=(GaugePathStep(edge_id="edge-000", forward=True),) * steps
    )

    def output_construction_is_too_late(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("output admission must precede ledger and result construction")

    monkeypatch.setattr(
        finite_group_kernel,
        "FiniteGroupGaugeContribution",
        output_construction_is_too_late,
    )
    monkeypatch.setattr(
        finite_group_kernel,
        "FiniteGroupGaugeHolonomyResult",
        type(
            "ForbiddenResultConstruction",
            (),
            {"model_construct": staticmethod(output_construction_is_too_late)},
        ),
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        finite_group_gauge_holonomy(field, path)
    assert error.value.errors()[0]["type"] == "lattice_gauge.finite_group.output_bound"


def test_smaller_s4_output_boundary_is_accepted() -> None:
    group, _ = _symmetric_group(4)
    field = _loop_field(group, 1)
    path = OrientedGaugePath.model_construct(
        steps=tuple(GaugePathStep(edge_id="edge-000", forward=True) for _ in range(50)),
        basepoint=None,
    )
    result = finite_group_gauge_holonomy(field, path)
    assert result.holonomy.index == group.identity
    assert len(result.contributions) == 50
