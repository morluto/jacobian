"""Tests for exact maximal-independent-set decision."""

from __future__ import annotations

from typing import NoReturn

import pytest
from pydantic import ValidationError

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationResourceExhaustedError,
)
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.coloring import _coloring_process as coloring_process
from jacobian.math.graphs.coloring._models import (
    EdgeKColorabilityResult,
    KColorabilityResult,
    MaximalIndependentSetRequest,
    MaximalIndependentSetResult,
    PrecoloringEdgeRepairResult,
)
from jacobian.math.graphs.coloring.operations import maximal_independent_set
from jacobian.math.graphs.values import (
    IndexedSimpleUndirectedGraph,
    SimpleUndirectedGraph,
)
from jacobian.process import BoundedProcessResult


def _request(
    *,
    vertex_count: int,
    edges: list[list[int]],
    candidate_set: list[int],
) -> MaximalIndependentSetRequest:
    return MaximalIndependentSetRequest.model_validate(
        {
            "graph": {"vertex_count": vertex_count, "edges": edges},
            "candidate_set": candidate_set,
        }
    )


def _maximal(request: MaximalIndependentSetRequest) -> MaximalIndependentSetResult:
    return maximal_independent_set(request.graph, request.candidate_set)


def test_path_candidate_is_maximal() -> None:
    result = _maximal(
        _request(
            vertex_count=4,
            edges=[[0, 1], [1, 2], [2, 3]],
            candidate_set=[0, 2],
        )
    )

    assert result.decision == "MAXIMAL"
    assert result.candidate_set == (0, 2)
    assert result.graph.vertex_count == 4
    assert (
        MaximalIndependentSetResult.model_validate_json(result.model_dump_json())
        == result
    )


def test_non_independent_candidate_returns_canonical_blocking_edge() -> None:
    result = _maximal(
        _request(
            vertex_count=3,
            edges=[[0, 1], [1, 2]],
            candidate_set=[0, 1],
        )
    )

    assert result.decision == "NOT_INDEPENDENT"
    assert result.blocking_edge == (0, 1)
    assert result.addable_vertex is None


def test_nonmaximal_candidate_returns_smallest_addable_vertex() -> None:
    result = _maximal(
        _request(
            vertex_count=4,
            edges=[[0, 1], [1, 2], [2, 3]],
            candidate_set=[0],
        )
    )

    assert result.decision == "INDEPENDENT_NOT_MAXIMAL"
    assert result.blocking_edge is None
    assert result.addable_vertex == 2


def test_empty_candidate_in_nonempty_graph_is_not_maximal() -> None:
    result = _maximal(_request(vertex_count=1, edges=[], candidate_set=[]))

    assert result.decision == "INDEPENDENT_NOT_MAXIMAL"
    assert result.addable_vertex == 0


def test_singleton_in_complete_graph_is_maximal() -> None:
    result = _maximal(
        _request(
            vertex_count=3,
            edges=[[0, 1], [0, 2], [1, 2]],
            candidate_set=[1],
        )
    )

    assert result.decision == "MAXIMAL"


def test_all_vertices_of_empty_graph_form_a_maximal_set() -> None:
    result = _maximal(_request(vertex_count=3, edges=[], candidate_set=[0, 1, 2]))

    assert result.decision == "MAXIMAL"


def test_null_graph_makes_the_empty_candidate_maximal() -> None:
    """The canonical value carries the null graph; the empty candidate set
    is its unique maximal independent set."""

    result = _maximal(_request(vertex_count=0, edges=[], candidate_set=[]))

    assert result.decision == "MAXIMAL"


@pytest.mark.parametrize(
    ("candidate_set", "message"),
    [
        ([1, 0], "strictly increasing"),
        ([0, 0], "duplicate"),
        ([0, 3], "0..vertex_count-1"),
    ],
)
def test_candidate_set_is_canonical_and_in_range(
    candidate_set: list[int],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        _request(vertex_count=3, edges=[], candidate_set=candidate_set)


@pytest.mark.parametrize(
    ("candidate_set", "code"),
    [
        ((0, 0), "graph.candidate_set_must_not_contain_duplicate_vertices"),
        ((0, 3), "graph.candidate_set_vertices_must_be_in_range"),
    ],
)
def test_native_candidate_set_admission_matches_wire_envelope(
    candidate_set: tuple[int, ...],
    code: str,
) -> None:
    graph = IndexedSimpleUndirectedGraph(vertex_count=3, edges=())

    with pytest.raises(OperationDomainValidationError) as error:
        maximal_independent_set(graph, candidate_set)

    assert error.value.errors()[0]["type"] == code


def test_result_rejects_witness_for_maximal_decision() -> None:
    with pytest.raises(ValidationError):
        MaximalIndependentSetResult(
            graph=_request(vertex_count=1, edges=[], candidate_set=[]).graph,
            candidate_set=(),
            decision="MAXIMAL",
            addable_vertex=0,
        )


def test_result_requires_matching_rejection_witness() -> None:
    with pytest.raises(ValidationError):
        MaximalIndependentSetResult(
            graph=_request(vertex_count=1, edges=[], candidate_set=[]).graph,
            candidate_set=(),
            decision="NOT_INDEPENDENT",
        )
    with pytest.raises(ValidationError):
        MaximalIndependentSetResult(
            graph=_request(vertex_count=1, edges=[], candidate_set=[]).graph,
            candidate_set=(),
            decision="INDEPENDENT_NOT_MAXIMAL",
        )


def test_coloring_worker_failure_is_typed_inconclusive_without_a_math_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formula construction and solving live behind the bounded process boundary."""

    def expired_worker(*_args: object, **_kwargs: object) -> BoundedProcessResult:
        return BoundedProcessResult(
            returncode=None,
            stdout=b"",
            stderr=b"",
            stdout_exceeded=False,
            stderr_exceeded=False,
            timed_out=True,
        )

    monkeypatch.setattr(coloring_process, "run_bounded_process", expired_worker)
    from jacobian.math.graphs.coloring._models import KColorabilityRequest
    from jacobian.math.graphs.coloring._tools import compute_k_colorability

    with pytest.raises(TimeoutError):
        compute_k_colorability(
            KColorabilityRequest.model_validate(
                {"graph": {"vertex_count": 2, "edges": [[0, 1]]}, "colors": 1}
            )
        )


def test_edgeless_vertex_coloring_bypasses_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker failure cannot obscure the trivial edgeless decision."""

    def worker_must_not_start(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("edgeless vertex coloring must not start a worker")

    monkeypatch.setattr(coloring_process, "run_bounded_process", worker_must_not_start)
    from jacobian.math.graphs.coloring._models import KColorabilityRequest
    from jacobian.math.graphs.coloring._tools import compute_k_colorability

    result = compute_k_colorability(
        KColorabilityRequest.model_validate(
            {"graph": {"vertex_count": 2, "edges": []}, "colors": 1}
        )
    )

    assert result.status == "DECIDED"
    assert result.colorable is True
    assert result.coloring is not None
    assert result.coloring.coloring == (0, 0)


class TestEdgeKColorability:
    def _petersen(self) -> SimpleUndirectedGraph:
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        return SimpleUndirectedGraph(
            vertices=("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"),
            edges=(
                ("0", "1"),
                ("1", "2"),
                ("2", "3"),
                ("3", "4"),
                ("0", "4"),
                ("5", "7"),
                ("7", "9"),
                ("6", "9"),
                ("6", "8"),
                ("5", "8"),
                ("0", "5"),
                ("1", "6"),
                ("2", "7"),
                ("3", "8"),
                ("4", "9"),
            ),
        )

    def test_petersen_not_3_edge_colorable(self) -> None:
        from jacobian.math.graphs.coloring._models import EdgeKColorabilityRequest
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_k_colorability,
        )

        result = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=self._petersen(), colors=3),
        )
        assert result.colorable is False
        assert result.coloring is None

    def test_petersen_4_edge_colorable_and_proper(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringCheckRequest,
            EdgeKColorabilityRequest,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_coloring_check,
            compute_edge_k_colorability,
        )

        g = self._petersen()
        result = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=g, colors=4)
        )
        assert result.colorable is True
        assert result.coloring is not None
        assert result.coloring.graph == g
        assert result.coloring.colors == 4
        assert len(result.coloring.coloring) == 15
        check = compute_edge_coloring_check(
            EdgeColoringCheckRequest(assignment=result.coloring),
        )
        assert check.proper is True

    def test_triangle_needs_3_edge_colors(self) -> None:
        from jacobian.math.graphs.coloring._models import EdgeKColorabilityRequest
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_k_colorability,
        )
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        g = SimpleUndirectedGraph(
            vertices=("0", "1", "2"),
            edges=(("0", "1"), ("1", "2"), ("0", "2")),
        )
        assert (
            compute_edge_k_colorability(
                EdgeKColorabilityRequest(graph=g, colors=2)
            ).colorable
            is False
        )
        assert (
            compute_edge_k_colorability(
                EdgeKColorabilityRequest(graph=g, colors=3)
            ).colorable
            is True
        )


class TestEdgeColoringRequestSchema:
    MAX_VERTICES = 256

    def _path_graph(self, vertex_count: int) -> SimpleUndirectedGraph:
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        labels = tuple(f"{index:02d}" for index in range(vertex_count))
        edges = tuple((labels[i], labels[i + 1]) for i in range(vertex_count - 1))
        return SimpleUndirectedGraph(vertices=labels, edges=edges)

    def test_published_schema_advertises_operation_specific_bounds(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringCheckRequest,
            EdgeKColorabilityRequest,
        )

        decide_graph = EdgeKColorabilityRequest.model_json_schema()["properties"][
            "graph"
        ]
        assert decide_graph["properties"]["vertices"]["maxItems"] == self.MAX_VERTICES
        assert decide_graph["properties"]["edges"]["maxItems"] == 2016
        assert "at most 256 vertices" in decide_graph["description"]
        assert "124992 incident-edge constraints" in decide_graph["description"]

        check_schema = EdgeColoringCheckRequest.model_json_schema()
        reference = check_schema["properties"]["assignment"]["$ref"]
        assignment = check_schema["$defs"][reference.rsplit("/", 1)[1]]
        assert assignment["properties"]["graph"] == decide_graph

    def test_sparse_graph_just_past_the_old_vertex_cap_is_admitted(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringCheckRequest,
            EdgeKColorabilityRequest,
        )

        g = self._path_graph(65)
        assert len(g.vertices) == 65
        request = EdgeKColorabilityRequest.model_validate(
            {"graph": g.model_dump(), "colors": 3}
        )
        assert request.graph == g
        assignment = EdgeColoringCheckRequest.model_validate(
            {
                "assignment": {
                    "graph": g.model_dump(),
                    "colors": 3,
                    "coloring": (0, 1) * 32,
                }
            }
        )
        assert assignment.assignment.graph == g

    def test_vertex_coloring_rejects_only_the_retained_formula_edge_envelope(
        self,
    ) -> None:
        from jacobian.catalog.models import OperationDomainValidationError
        from jacobian.math.graphs.coloring._models import KColorabilityRequest
        from jacobian.math.graphs.coloring._tools import compute_k_colorability
        from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

        edges = tuple(
            (left, right) for left in range(65) for right in range(left + 1, 65)
        )[:2017]
        request = KColorabilityRequest(
            graph=IndexedSimpleUndirectedGraph(vertex_count=65, edges=edges),
            colors=3,
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_k_colorability(request)
        assert (
            exc_info.value.errors()[0]["type"]
            == "graph.coloring_edge_count_exceeds_formula_bound"
        )

    def test_65_vertex_boundary_request_is_admitted(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringAssignment,
            EdgeColoringCheckRequest,
            EdgeKColorabilityRequest,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_coloring_check,
            compute_edge_k_colorability,
        )

        g = self._path_graph(65)
        decided = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=g, colors=2)
        )
        assert decided.colorable is True
        checked = compute_edge_coloring_check(
            EdgeColoringCheckRequest(
                assignment=EdgeColoringAssignment(
                    graph=g, colors=2, coloring=(0, 1) * 32
                )
            )
        )
        assert checked.proper is True


class TestEdgeColoringCheck:
    def _petersen(self) -> SimpleUndirectedGraph:
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        return SimpleUndirectedGraph(
            vertices=("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"),
            edges=(
                ("0", "1"),
                ("1", "2"),
                ("2", "3"),
                ("3", "4"),
                ("0", "4"),
                ("5", "7"),
                ("7", "9"),
                ("6", "9"),
                ("6", "8"),
                ("5", "8"),
                ("0", "5"),
                ("1", "6"),
                ("2", "7"),
                ("3", "8"),
                ("4", "9"),
            ),
        )

    def test_proper_coloring_accepted(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringAssignment,
            EdgeColoringCheckRequest,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_coloring_check,
        )

        g = self._petersen()
        coloring = (1, 0, 1, 3, 2, 3, 0, 3, 1, 2, 0, 2, 2, 0, 1)
        result = compute_edge_coloring_check(
            EdgeColoringCheckRequest(
                assignment=EdgeColoringAssignment(graph=g, colors=4, coloring=coloring)
            ),
        )
        assert result.proper is True
        assert result.blocking_edge is None
        assert result.assignment.colors == 4

    def test_improper_coloring_reports_blocking_edge(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringAssignment,
            EdgeColoringCheckRequest,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_coloring_check,
        )
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        g = SimpleUndirectedGraph(
            vertices=("0", "1", "2"),
            edges=(("0", "1"), ("1", "2")),
        )
        # edges (0,1) and (1,2) share vertex 1; same color is improper.
        result = compute_edge_coloring_check(
            EdgeColoringCheckRequest(
                assignment=EdgeColoringAssignment(graph=g, colors=2, coloring=(0, 0))
            ),
        )
        assert result.proper is False
        assert result.blocking_edge is not None
        assert result.conflicting_edge is not None

    def test_rejects_wrong_length_assignment(self) -> None:
        from jacobian.math.graphs.coloring._models import EdgeColoringAssignment
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        g = SimpleUndirectedGraph(
            vertices=("0", "1"),
            edges=(("0", "1"),),
        )
        with pytest.raises(ValidationError):
            EdgeColoringAssignment(graph=g, colors=2, coloring=(0, 1))


def _petersen_graph() -> SimpleUndirectedGraph:
    from jacobian.math.graphs.values import SimpleUndirectedGraph

    return SimpleUndirectedGraph(
        vertices=("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"),
        edges=(
            ("0", "1"),
            ("1", "2"),
            ("2", "3"),
            ("3", "4"),
            ("0", "4"),
            ("5", "7"),
            ("7", "9"),
            ("6", "9"),
            ("6", "8"),
            ("5", "8"),
            ("0", "5"),
            ("1", "6"),
            ("2", "7"),
            ("3", "8"),
            ("4", "9"),
        ),
    )


class TestCanonicalEdgeColoringValue:
    """The k_decide witness composes into graph.edge_coloring.check unchanged."""

    def test_serialized_witness_feeds_the_checker_unchanged(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringCheckRequest,
            EdgeKColorabilityRequest,
            EdgeKColorabilityResult,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_coloring_check,
            compute_edge_k_colorability,
        )

        result = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=_petersen_graph(), colors=4)
        )
        serialized = EdgeKColorabilityResult.model_validate(result.model_dump())
        request = EdgeColoringCheckRequest.model_validate(
            {"assignment": serialized.model_dump()["coloring"]}
        )
        check = compute_edge_coloring_check(request)
        assert check.proper is True
        assert check.assignment == serialized.coloring

    def test_forged_witness_must_bind_the_result_source(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            EdgeColoringAssignment,
            EdgeKColorabilityResult,
        )

        triangle = _triangle_graph()
        petersen = _petersen_graph()
        with pytest.raises(ValidationError):
            EdgeKColorabilityResult(
                graph=petersen,
                colors=3,
                status="DECIDED",
                colorable=True,
                coloring=EdgeColoringAssignment(
                    graph=triangle, colors=3, coloring=(0, 1, 2)
                ),
                edge_count=len(petersen.edges),
            )


def _triangle_graph() -> SimpleUndirectedGraph:
    from jacobian.math.graphs.values import SimpleUndirectedGraph

    return SimpleUndirectedGraph(
        vertices=("0", "1", "2"),
        edges=(("0", "1"), ("1", "2"), ("0", "2")),
    )


class TestSolverConflictBudget:
    def test_budget_exceeded_raises_timeout(self) -> None:
        """A conflict budget of 1 cannot decide the Petersen graph, so the
        operation raises an execution timeout without a colorability claim."""
        from jacobian.math.graphs.coloring._models import (
            EdgeKColorabilityRequest,
        )
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_k_colorability,
        )

        request = EdgeKColorabilityRequest(
            graph=_petersen_graph(), colors=3, solver_conflicts=1
        )
        with pytest.raises(OperationResourceExhaustedError):
            compute_edge_k_colorability(request)

    def test_default_budget_still_decides_petersen_negative(self) -> None:
        from jacobian.math.graphs.coloring._models import EdgeKColorabilityRequest
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_k_colorability,
        )

        result = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=_petersen_graph(), colors=3)
        )
        assert result.status == "DECIDED"
        assert result.colorable is False

    def test_produced_outcomes_round_trip_through_full_validation(self) -> None:
        """Results built from the producing solve must equal their fully
        validated reconstruction, so the skipped replay invariant holds."""
        from jacobian.math.graphs.coloring._models import EdgeKColorabilityRequest
        from jacobian.math.graphs.coloring._tools import (
            compute_edge_k_colorability,
        )

        petersen = _petersen_graph()
        negative = compute_edge_k_colorability(
            EdgeKColorabilityRequest(graph=petersen, colors=3)
        )
        assert EdgeKColorabilityResult.model_validate(negative.model_dump()) == negative
        with pytest.raises(OperationResourceExhaustedError):
            compute_edge_k_colorability(
                EdgeKColorabilityRequest(graph=petersen, colors=3, solver_conflicts=1)
            )


class TestVertexKColorability:
    def _k4(self) -> IndexedSimpleUndirectedGraph:
        from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

        return IndexedSimpleUndirectedGraph(
            vertex_count=4,
            edges=((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        )

    def test_null_graph_is_decided_colorable_with_an_empty_witness(self) -> None:
        """The null graph is k-colorable for every palette; the produced
        result must round-trip through full validation."""
        from jacobian.math.graphs.coloring._models import (
            KColorabilityRequest,
            KColorabilityResult,
        )
        from jacobian.math.graphs.coloring._tools import compute_k_colorability
        from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

        result = compute_k_colorability(
            KColorabilityRequest(
                graph=IndexedSimpleUndirectedGraph(vertex_count=0, edges=()),
                colors=3,
            )
        )
        assert result.status == "DECIDED"
        assert result.colorable is True
        assert result.coloring is not None
        assert result.coloring.coloring == ()
        assert result.vertex_count == 0
        assert KColorabilityResult.model_validate(result.model_dump()) == result

    def test_edgeless_graph_just_past_the_old_vertex_cap_is_admitted(self) -> None:
        """A 65-vertex edgeless graph has no adjacency constraints to charge."""
        from jacobian.math.graphs.coloring._models import KColorabilityRequest
        from jacobian.math.graphs.coloring._tools import compute_k_colorability
        from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

        request = KColorabilityRequest(
            graph=IndexedSimpleUndirectedGraph(vertex_count=65, edges=()),
            colors=1,
        )
        result = compute_k_colorability(request)
        assert result.status == "DECIDED"
        assert result.colorable is True
        assert result.coloring is not None
        assert result.coloring.coloring == (0,) * 65

    def test_triangle_decision_carries_a_proper_witness(self) -> None:
        from jacobian.math.graphs.coloring._models import KColorabilityRequest
        from jacobian.math.graphs.coloring._tools import compute_k_colorability

        request = KColorabilityRequest.model_validate(
            {
                "graph": {
                    "vertex_count": 3,
                    "edges": [[0, 1], [1, 2], [0, 2]],
                },
                "colors": 3,
            }
        )
        result = compute_k_colorability(request)
        assert result.status == "DECIDED"
        assert result.colorable is True
        assert result.coloring is not None
        assert len(result.coloring.coloring) == 3
        assert all(
            result.coloring.coloring[left] != result.coloring.coloring[right]
            for left, right in request.graph.edges
        )

    def test_budget_exceeded_raises_timeout(self) -> None:
        """A conflict budget of 1 cannot decide the complete graph K4 under
        three colors, so the operation raises an execution timeout without a
        colorability claim."""
        from jacobian.math.graphs.coloring._models import (
            KColorabilityRequest,
        )
        from jacobian.math.graphs.coloring._tools import compute_k_colorability

        request = KColorabilityRequest(graph=self._k4(), colors=3, solver_conflicts=1)
        with pytest.raises(OperationResourceExhaustedError):
            compute_k_colorability(request)

    def test_default_budget_still_decides_k4_negative(self) -> None:
        from jacobian.math.graphs.coloring._models import KColorabilityRequest
        from jacobian.math.graphs.coloring._tools import compute_k_colorability

        result = compute_k_colorability(
            KColorabilityRequest(graph=self._k4(), colors=3)
        )
        assert result.status == "DECIDED"
        assert result.colorable is False
        assert result.coloring is None

    def test_positive_witness_shape_is_enforced(self) -> None:
        from jacobian.math.graphs.coloring._models import (
            KColorabilityResult,
        )
        from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

        path = IndexedSimpleUndirectedGraph(vertex_count=3, edges=((0, 1), (1, 2)))
        base = {
            "graph": path,
            "colors": 2,
            "status": "DECIDED",
            "colorable": True,
            "vertex_count": 3,
        }
        with pytest.raises(ValidationError):
            KColorabilityResult.model_validate({**base, "coloring": (0, 1)})
        with pytest.raises(ValidationError):
            KColorabilityResult.model_validate({**base, "coloring": (0, 1, 2)})
        with pytest.raises(ValidationError):
            KColorabilityResult.model_validate(
                {**base, "coloring": (0, 1, 0), "vertex_count": 2}
            )


@pytest.mark.parametrize("kind", ["vertex", "edge", "repair"])
def test_coloring_operation_accepts_only_its_valid_terminal_frames(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from itertools import product

    from jacobian.math.graphs.coloring.operations import (
        edge_k_colorability,
        k_colorability,
        precoloring_edge_repair,
    )

    indexed = IndexedSimpleUndirectedGraph(vertex_count=3, edges=((0, 1), (1, 2)))
    labeled = SimpleUndirectedGraph(
        vertices=("a", "b", "c"), edges=(("a", "b"), ("b", "c"))
    )

    def operate() -> (
        KColorabilityResult | EdgeKColorabilityResult | PrecoloringEdgeRepairResult
    ):
        if kind == "edge":
            return edge_k_colorability(labeled, 2, 100)
        if kind == "vertex":
            return k_colorability(indexed, 2, 100)
        return precoloring_edge_repair(indexed, 2, ((0, 1),), 100)

    # For a path, a proper binary coloring alternates. With its first
    # vertex pinned to 1, exactly one of the two orientations is optimal.
    witnesses = {
        "edge": [[0, 1], [1, 0]],
        "vertex": [[0, 1, 0], [1, 0, 1]],
        "repair": [[1, 0, 1]],
    }[kind]
    positive_tag = "optimal" if kind == "repair" else "sat"
    width = len(witnesses[0])
    candidates = [None, [], [True] * width, [2] * width, [0] * width, *witnesses]
    for outcome, witness in product(("sat", "unsat", "optimal"), candidates):
        frame = encode_worker_result_frame({"outcome": outcome, "coloring": witness})
        reply = BoundedProcessResult(0, frame, b"", False, False, False)
        monkeypatch.setattr(
            coloring_process,
            "run_bounded_process",
            lambda *args, reply=reply, **kwargs: reply,
        )
        negative = kind != "repair" and outcome == "unsat" and witness is None
        positive = outcome == positive_tag and witness in witnesses
        if negative or positive:
            result = operate()
            assert (
                None if result.coloring is None else list(result.coloring.coloring)
            ) == witness
        else:
            with pytest.raises(OperationBackendError) as failure:
                operate()
            assert failure.value.reason == BackendFailureReason.MALFORMED_RESPONSE
