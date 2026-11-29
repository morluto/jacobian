"""Tests for graph morphism operations."""

from collections.abc import Iterator
from itertools import combinations, pairwise, permutations

import pytest
from pydantic import ValidationError

from jacobian._execution import (
    OperationExecutionTimeoutError,
    OperationWorkLedger,
    bind_request_deadline,
    request_execution,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs.morphisms._models import (
    FixedLengthCycleResult,
    GraphHomomorphism,
    GraphHomomorphismObstruction,
    GraphVertexMap,
    GraphVertexMapRow,
    HomomorphismCheckRequest,
    HomomorphismCheckResult,
    SubgraphPatternFindResult,
)
from jacobian.math.graphs.morphisms._tools import (
    TOOLS,
    _compute_homomorphism_check,
)
from jacobian.math.graphs.morphisms.operations import (
    MAX_MORPHISM_RETAINED_LABEL_CHARACTERS,
    fixed_length_cycle,
    homomorphism_check,
    subgraph_pattern_find,
    verify_fixed_length_cycle,
    verify_homomorphism_check,
    verify_subgraph_pattern_find,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def test_catalog_contains_only_audited_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "graph.cycle.fixed_length.decide",
        "graph.homomorphism.check",
        "graph.subgraph_pattern.find",
    }


def test_cycle_and_subgraph_metadata_state_the_representation_limit() -> None:
    """Discovery separates the 64-vertex carrier from search admission."""

    declarations = {tool.operation_id: tool for tool in TOOLS}
    cycle = declarations["graph.cycle.fixed_length.decide"]
    subgraph = declarations["graph.subgraph_pattern.find"]

    assert "64 vertices" in cycle.request_type.model_json_schema()["description"]
    assert "64 vertices" in subgraph.request_type.model_json_schema()["description"]
    assert "20 vertices" not in cycle.description
    assert "20 vertices" not in subgraph.description


def test_native_operations_accept_canonical_graph_values() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("a", "b", "c"),
        edges=(("a", "b"), ("a", "c"), ("b", "c")),
    )
    vertex_map = _vertex_map(
        ("a", "b", "c"),
        graph.edges,
        ("x", "y", "z"),
        (("x", "y"), ("x", "z"), ("y", "z")),
        (("a", "x"), ("b", "y"), ("c", "z")),
    )
    assert homomorphism_check(vertex_map).status == "HOMOMORPHISM"
    assert fixed_length_cycle(graph, 3).decision == "EXISTS"
    assert subgraph_pattern_find(graph, graph).decision == "EXISTS"


def _vertex_map(
    source_vertices: tuple[str, ...],
    source_edges: tuple[tuple[str, str], ...],
    target_vertices: tuple[str, ...],
    target_edges: tuple[tuple[str, str], ...],
    rows: tuple[tuple[str, str], ...],
) -> GraphVertexMap:
    return GraphVertexMap(
        source_graph=SimpleUndirectedGraph(
            vertices=source_vertices,
            edges=source_edges,
        ),
        target_graph=SimpleUndirectedGraph(
            vertices=target_vertices,
            edges=target_edges,
        ),
        rows=tuple(
            GraphVertexMapRow(source_vertex=source, target_vertex=target)
            for source, target in rows
        ),
    )


def test_homomorphism_check_returns_source_bound_checked_map() -> None:
    """Rows are canonical by label even when a graph's display order is not."""

    vertex_map = _vertex_map(
        ("b", "a"),
        (("a", "b"),),
        ("y", "x"),
        (("x", "y"),),
        (("a", "x"), ("b", "y")),
    )
    result = _compute_homomorphism_check(
        HomomorphismCheckRequest(vertex_map=vertex_map)
    )
    assert result.status == "HOMOMORPHISM"
    assert result.obstruction is None
    assert result.homomorphism == GraphHomomorphism(vertex_map=vertex_map)


def test_homomorphism_check_returns_first_edge_image_nonedge() -> None:
    vertex_map = _vertex_map(
        ("a", "b", "c"),
        (("a", "b"), ("a", "c")),
        ("x", "y"),
        (("x", "y"),),
        (("a", "x"), ("b", "x"), ("c", "y")),
    )
    result = _compute_homomorphism_check(
        HomomorphismCheckRequest(vertex_map=vertex_map)
    )
    assert result.status == "EDGE_IMAGE_NOT_EDGE"
    assert result.homomorphism is None
    assert result.obstruction == GraphHomomorphismObstruction(
        vertex_map=vertex_map,
        source_edge=("a", "b"),
        image_vertices=("x", "x"),
    )


def test_homomorphism_verifier_round_trips_and_rejects_forged_claims() -> None:
    vertex_map = _vertex_map(
        ("a", "b"),
        (("a", "b"),),
        ("x", "y"),
        (("x", "y"),),
        (("a", "x"), ("b", "y")),
    )
    result = homomorphism_check(vertex_map)
    decoded = HomomorphismCheckResult.model_validate_json(result.model_dump_json())
    assert verify_homomorphism_check(decoded)

    payload = result.model_dump(mode="json")
    payload["homomorphism"]["vertex_map"]["target_graph"]["edges"] = []
    forged = HomomorphismCheckResult.model_validate(payload)
    assert forged.homomorphism is not None
    assert not verify_homomorphism_check(forged)

    obstruction_map = _vertex_map(
        ("a", "b"),
        (("a", "b"),),
        ("x",),
        (),
        (("a", "x"), ("b", "x")),
    )
    obstruction = homomorphism_check(obstruction_map)
    decoded_obstruction = HomomorphismCheckResult.model_validate_json(
        obstruction.model_dump_json()
    )
    assert verify_homomorphism_check(decoded_obstruction)
    obstruction_payload = obstruction.model_dump(mode="json")
    obstruction_payload["obstruction"]["source_edge"] = ["b", "a"]
    forged_obstruction = HomomorphismCheckResult.model_validate(obstruction_payload)
    assert not verify_homomorphism_check(forged_obstruction)


def test_homomorphism_check_accepts_edgeless_noninjective_map() -> None:
    vertex_map = _vertex_map(
        ("a", "b"),
        (),
        ("x",),
        (),
        (("a", "x"), ("b", "x")),
    )
    result = _compute_homomorphism_check(
        HomomorphismCheckRequest(vertex_map=vertex_map)
    )
    assert result.status == "HOMOMORPHISM"
    assert result.homomorphism is not None


def test_vertex_map_rejects_incomplete_out_of_order_and_foreign_rows() -> None:
    source = SimpleUndirectedGraph(vertices=("a", "b"), edges=(("a", "b"),))
    target = SimpleUndirectedGraph(vertices=("x", "y"), edges=(("x", "y"),))

    with pytest.raises(ValidationError):
        GraphVertexMap(
            source_graph=source,
            target_graph=target,
            rows=(GraphVertexMapRow(source_vertex="a", target_vertex="x"),),
        )
    with pytest.raises(ValidationError):
        GraphVertexMap(
            source_graph=source,
            target_graph=target,
            rows=(
                GraphVertexMapRow(source_vertex="b", target_vertex="y"),
                GraphVertexMapRow(source_vertex="a", target_vertex="x"),
            ),
        )
    with pytest.raises(ValidationError):
        GraphVertexMap(
            source_graph=source,
            target_graph=target,
            rows=(
                GraphVertexMapRow(source_vertex="a", target_vertex="x"),
                GraphVertexMapRow(source_vertex="b", target_vertex="z"),
            ),
        )


def test_homomorphism_result_requires_its_claim_payload() -> None:
    with pytest.raises(ValidationError):
        HomomorphismCheckResult(
            status="EDGE_IMAGE_NOT_EDGE",
        )


def test_homomorphism_check_orders_edge_obstructions_canonically() -> None:
    def first_obstruction(
        source_edges: tuple[tuple[str, str], ...],
    ) -> GraphHomomorphismObstruction:
        vertex_map = _vertex_map(
            ("a", "b", "c"),
            source_edges,
            ("x", "y"),
            (("x", "y"),),
            (("a", "x"), ("b", "x"), ("c", "x")),
        )
        result = _compute_homomorphism_check(
            HomomorphismCheckRequest(vertex_map=vertex_map)
        )
        assert result.obstruction is not None
        return result.obstruction

    assert first_obstruction((("a", "b"), ("a", "c"))).source_edge == (
        "a",
        "b",
    )
    assert first_obstruction((("a", "c"), ("a", "b"))).source_edge == (
        "a",
        "b",
    )


def test_homomorphism_check_has_no_transport_derived_ceiling() -> None:
    vertex_map = _vertex_map(
        ("a" * 100,),
        (),
        ("b" * 100,),
        (),
        (("a" * 100, "b" * 100),),
    )
    result = _compute_homomorphism_check(
        HomomorphismCheckRequest(vertex_map=vertex_map)
    )

    assert result.status == "HOMOMORPHISM"


def test_homomorphism_check_rejects_unbounded_retained_labels() -> None:
    label = "a" * (MAX_MORPHISM_RETAINED_LABEL_CHARACTERS // 6 + 1)
    vertex_map = _vertex_map((label,), (), ("b",), (), ((label, "b"),))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        homomorphism_check(vertex_map)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.morphism.retained_labels_exceed_bound"
    )


def _canonical_graph(
    vertices: list[str] | tuple[str, ...],
    edges: list[list[str]] | tuple[tuple[str, str], ...],
) -> SimpleUndirectedGraph:
    return SimpleUndirectedGraph(
        vertices=tuple(vertices),
        edges=tuple((edge[0], edge[1]) for edge in edges),
    )


def test_positive_claims_admit_the_actual_witness_labels() -> None:
    labels = ("a", "b", "c")
    edges = tuple(combinations(labels, 2))
    triangle = SimpleUndirectedGraph(vertices=labels, edges=edges)
    # The unused label fits in the carrier once. A witness consisting of
    # the short labels fits even though three copies of the longest would not.
    large_label = "z" * (MAX_MORPHISM_RETAINED_LABEL_CHARACTERS // 4)
    graph = SimpleUndirectedGraph(vertices=(*labels, large_label), edges=edges)
    cycle = FixedLengthCycleResult(
        graph=graph, decision="EXISTS", length=3, cycle=labels
    )
    embedding = SubgraphPatternFindResult(
        pattern=triangle, host=graph, decision="EXISTS", vertex_map=labels
    )
    assert verify_fixed_length_cycle(cycle)
    assert verify_subgraph_pattern_find(embedding)
    foreign = ("z" * (MAX_MORPHISM_RETAINED_LABEL_CHARACTERS + 1), *labels[1:])
    assert not verify_fixed_length_cycle(cycle.model_copy(update={"cycle": foreign}))
    assert not verify_subgraph_pattern_find(
        embedding.model_copy(update={"vertex_map": foreign})
    )


def _graphs_on(labels: tuple[str, ...]) -> Iterator[SimpleUndirectedGraph]:
    edges = tuple(combinations(sorted(labels), 2))
    for mask in range(1 << len(edges)):
        yield SimpleUndirectedGraph(
            vertices=labels,
            edges=tuple(e for i, e in enumerate(edges) if mask & (1 << i)),
        )


def test_small_searches_match_permutations() -> None:
    # Include chords, isolated vertices, empty embeddings and non-lexical
    # display order. Witness positions belong to that order.
    for host in _graphs_on(("d", "b", "c", "a")):
        edges = {frozenset(edge) for edge in host.edges}
        for length in (3, 4):
            cycles = {
                seq
                for seq in permutations(host.vertices, length)
                if all(frozenset(edge) in edges for edge in pairwise((*seq, seq[0])))
            }
            cycle = fixed_length_cycle(host, length)
            assert cycle.decision == ("EXISTS" if cycles else "DOES_NOT_EXIST")
            assert cycle.cycle in cycles if cycles else cycle.cycle == ()
        for labels in ((), ("z", "x", "y")):
            for pattern in _graphs_on(labels):
                placements = set()
                for image in permutations(host.vertices, len(labels)):
                    mapping = dict(zip(labels, image, strict=True))
                    if all(
                        frozenset((mapping[u], mapping[v])) in edges
                        for u, v in pattern.edges
                    ):
                        placements.add(image)
                embedded = subgraph_pattern_find(pattern, host)
                assert embedded.decision == (
                    "EXISTS" if placements else "DOES_NOT_EXIST"
                )
                assert (
                    embedded.vertex_map in placements
                    if placements
                    else embedded.vertex_map == ()
                )


@pytest.mark.parametrize("length", (32, 47, 61))
def test_fixed_length_search_finishes_on_long_paths(length: int) -> None:
    vertices = tuple(f"v{i:02d}" for i in range(64))
    graph = SimpleUndirectedGraph(vertices=vertices, edges=tuple(pairwise(vertices)))
    result = fixed_length_cycle(graph, length)
    assert result.decision == "DOES_NOT_EXIST"
    assert verify_fixed_length_cycle(result)


@pytest.mark.parametrize("core_size", (7, 8, 9))
def test_clique_embedding_uses_distinct_images_in_nested_degree_domains(
    core_size: int,
) -> None:
    # A clique with one missing edge has clique number core_size - 1;
    # adding private leaves cannot increase it. The pendant leaves keep the
    # deficient endpoints in the degree domains, so their nonedge matters.
    p = tuple(f"p{i}" for i in range(9))
    pattern = SimpleUndirectedGraph(vertices=p, edges=tuple(combinations(p[:8], 2)))
    core = tuple(f"a{i}" for i in range(core_size))
    leaves = tuple(f"z{i}" for i in range(core_size))
    host = SimpleUndirectedGraph(
        vertices=core + leaves,
        edges=(*tuple(combinations(core, 2))[1:], *zip(core, leaves, strict=True)),
    )
    result = subgraph_pattern_find(pattern, host)
    assert result.decision == ("EXISTS" if core_size >= 9 else "DOES_NOT_EXIST")
    assert verify_subgraph_pattern_find(result)


def test_verifiers_require_canonical_sources_and_recognized_decisions() -> None:
    graph = SimpleUndirectedGraph(vertices=("a", "b", "c"), edges=(("a", "b"),))
    pattern = SimpleUndirectedGraph(
        vertices=graph.vertices, edges=tuple(combinations(graph.vertices, 2))
    )
    cycle = FixedLengthCycleResult(graph=graph, decision="DOES_NOT_EXIST", length=3)
    embedding = SubgraphPatternFindResult(
        pattern=pattern, host=graph, decision="DOES_NOT_EXIST"
    )
    for decision in ("UNKNOWN", None, False):
        assert not verify_fixed_length_cycle(
            cycle.model_copy(update={"decision": decision})
        )
        assert not verify_subgraph_pattern_find(
            embedding.model_copy(update={"decision": decision})
        )
    for length, witness in ((0, ()), (2, ("a", "b")), (False, ())):
        assert not verify_fixed_length_cycle(
            cycle.model_copy(
                update={"decision": "EXISTS", "length": length, "cycle": witness}
            )
        )
    for invalid_source in (
        graph.model_copy(update={"vertices": ("a", "a", "b", "c")}),
        graph.model_copy(update={"edges": (("b", "a"),)}),
        graph.model_copy(update={"edges": (("a", "b"), ("a", "b"))}),
        SimpleUndirectedGraph.model_construct(),
    ):
        assert not verify_fixed_length_cycle(
            cycle.model_copy(update={"graph": invalid_source})
        )
        assert not verify_subgraph_pattern_find(
            embedding.model_copy(update={"host": invalid_source})
        )


class TestFixedLengthCycle:
    def test_early_cycle_witness_precedes_oversized_path_estimate(self) -> None:
        labels = [f"v{i:02d}" for i in range(64)]
        graph = _canonical_graph(
            labels, [list(edge) for edge in combinations(labels, 2)]
        )
        result = fixed_length_cycle(graph, 4)
        assert result.decision == "EXISTS"
        assert result.cycle == tuple(labels[:4])
        assert verify_fixed_length_cycle(result)

    @pytest.mark.parametrize(("side", "length"), ((20, 13), (32, 63)))
    def test_large_bipartite_odd_cycle_is_rejected_before_complete_search(
        self,
        side: int,
        length: int,
    ) -> None:
        left = [f"a{index:02d}" for index in range(side)]
        right = [f"b{index:02d}" for index in range(side)]
        graph = _canonical_graph(left + right, [[u, v] for u in left for v in right])
        with pytest.raises(OperationDomainValidationError) as exc_info:
            fixed_length_cycle(graph, length)
        assert exc_info.value.errors()[0]["type"] == "graph.cycle.search_bound"
        claim = FixedLengthCycleResult(
            graph=graph, decision="DOES_NOT_EXIST", length=length, cycle=()
        )
        with pytest.raises(OperationResourceAdmissionError) as exc_info:
            verify_fixed_length_cycle(claim)
        assert exc_info.value.errors()[0]["type"] == "graph.cycle.search_bound"

    def test_cycle_checks_parent_deadline_after_final_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = {"now": 0.0}
        original_charge = OperationWorkLedger.charge

        def charge_and_expire(ledger: OperationWorkLedger, units: int = 1) -> None:
            original_charge(ledger, units)
            clock["now"] = 2.0

        monkeypatch.setattr(OperationWorkLedger, "charge", charge_and_expire)
        monkeypatch.setattr("jacobian._execution.time.monotonic", lambda: clock["now"])
        graph = _canonical_graph(["a", "b", "c"], [["a", "b"], ["a", "c"], ["b", "c"]])
        with request_execution(0.0):
            bind_request_deadline(1.0)
            with pytest.raises(OperationExecutionTimeoutError):
                fixed_length_cycle(graph, 3)

    def test_distinct_from_girth(self) -> None:
        # A graph with a 3-cycle and a 4-cycle: asking for length 4 still finds
        # the 4-cycle even though the girth is 3.
        from jacobian.math.graphs.morphisms._models import FixedLengthCycleRequest
        from jacobian.math.graphs.morphisms._tools import (
            _compute_fixed_length_cycle,
        )

        g = _canonical_graph(
            ["a", "b", "c", "d"],
            [["a", "b"], ["a", "d"], ["b", "c"], ["a", "c"], ["c", "d"]],
        )
        r3 = _compute_fixed_length_cycle(FixedLengthCycleRequest(graph=g, length=3))
        r4 = _compute_fixed_length_cycle(FixedLengthCycleRequest(graph=g, length=4))
        assert r3.decision == "EXISTS"
        assert r4.decision == "EXISTS"

    def test_rejects_length_too_large(self) -> None:
        from jacobian.math.graphs.morphisms._models import FixedLengthCycleRequest
        from jacobian.math.graphs.morphisms._tools import (
            _compute_fixed_length_cycle,
        )

        g = _canonical_graph(["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]])
        request = FixedLengthCycleRequest(graph=g, length=4)
        with pytest.raises(OperationDomainValidationError):
            _compute_fixed_length_cycle(request)

    def test_composes_with_canonical_graph(self) -> None:
        # Verify direct composition with graph API: explicit_graph output can be passed unchanged.
        from jacobian.math.graphs.morphisms._models import FixedLengthCycleRequest
        from jacobian.math.graphs.morphisms._tools import (
            _compute_fixed_length_cycle,
        )
        from jacobian.math.graphs.operations import explicit_graph

        g = explicit_graph(
            vertices=("a", "b", "c"), edges=(("a", "b"), ("b", "c"), ("a", "c"))
        )
        # explicit_graph returns canonical SimpleUndirectedGraph; pass directly
        result = _compute_fixed_length_cycle(FixedLengthCycleRequest(graph=g, length=3))
        assert result.decision == "EXISTS"

    def test_negative_cycle_claim_rejects_length_beyond_its_source(self) -> None:
        # A negative conclusion must stay inside the native cycle domain.
        triangle = _canonical_graph(
            ["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]]
        )
        forged = FixedLengthCycleResult(
            graph=triangle,
            decision="DOES_NOT_EXIST",
            length=10_000_000_000,
            cycle=(),
        )
        assert not verify_fixed_length_cycle(forged)

    def test_negative_decision_is_structural_inside_request_domain(self) -> None:
        from jacobian.math.graphs.morphisms._models import (
            MORPHISM_MAX_VERTICES,
            FixedLengthCycleRequest,
            FixedLengthCycleResult,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_fixed_length_cycle,
        )

        # A path on 6 vertices has no triangle; the honest negative result
        # round-trips structurally within the admitted request domain.
        path_edges = [[chr(ord("a") + i), chr(ord("a") + i + 1)] for i in range(5)]
        g = _canonical_graph(list("abcdef"), path_edges)
        result = _compute_fixed_length_cycle(FixedLengthCycleRequest(graph=g, length=3))
        assert result.decision == "DOES_NOT_EXIST"
        revalidated = FixedLengthCycleResult(
            graph=g, decision=result.decision, length=result.length, cycle=result.cycle
        )
        assert revalidated.decision == "DOES_NOT_EXIST"
        assert revalidated.cycle == ()

        triangle = _canonical_graph(
            ["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]]
        )
        forged_existing = FixedLengthCycleResult(
            graph=triangle, decision="DOES_NOT_EXIST", length=3, cycle=()
        )
        assert not verify_fixed_length_cycle(forged_existing)

        # Outside the bounded request domain a negative decision is not
        # exact: reject an oversized retained graph with no witness check
        # to lean on.
        labels = [f"v{i}" for i in range(MORPHISM_MAX_VERTICES + 1)]
        big = _canonical_graph(labels, [list(e) for e in combinations(labels, 2)][:10])
        forged = FixedLengthCycleResult(graph=big, decision="DOES_NOT_EXIST", length=3)
        assert not verify_fixed_length_cycle(forged)

    def test_positive_witness_still_validates_beyond_search_domain(self) -> None:
        # A witness can be checked all the way to the graph carrier limit,
        # independently of the searchable graph size.
        from jacobian.math.graphs.values import MAX_ENCODED_SIMPLE_GRAPH_VERTICES

        n = MAX_ENCODED_SIMPLE_GRAPH_VERTICES
        labels = [f"v{i}" for i in range(n)]
        cyc = [sorted((f"v{i}", f"v{(i + 1) % n}")) for i in range(n)]
        g = _canonical_graph(labels, cyc)
        result = FixedLengthCycleResult(
            graph=g,
            decision="EXISTS",
            length=n,
            cycle=tuple(labels),
        )
        assert result.decision == "EXISTS"
        assert verify_fixed_length_cycle(result)

        huge = "v" * (6 * 1024 * 1024)
        oversized = _canonical_graph(
            [huge, "w0", "w1"], [[huge, "w0"], ["w0", "w1"], [huge, "w1"]]
        )
        forged_oversized = FixedLengthCycleResult(
            graph=oversized,
            decision="EXISTS",
            length=3,
            cycle=(huge, "w0", "w1"),
        )
        assert not verify_fixed_length_cycle(forged_oversized)


class TestSubgraphPatternFind:
    def test_early_embedding_precedes_oversized_assignment_family(self) -> None:
        pattern_labels = [f"p{i:02d}" for i in range(6)]
        host_labels = [f"h{i:02d}" for i in range(64)]
        pattern = _canonical_graph(
            pattern_labels,
            [list(edge) for edge in combinations(pattern_labels, 2)],
        )
        host = _canonical_graph(
            host_labels, [list(edge) for edge in combinations(host_labels, 2)]
        )
        result = subgraph_pattern_find(pattern, host)
        assert result.decision == "EXISTS"
        assert result.vertex_map == tuple(host_labels[:6])
        assert verify_subgraph_pattern_find(result)

    @pytest.mark.parametrize("part_size", (8, 9))
    def test_large_partite_clique_obstruction_is_rejected_before_complete_search(
        self,
        part_size: int,
    ) -> None:
        pattern_labels = [f"p{index}" for index in range(8)]
        pattern = _canonical_graph(
            pattern_labels, [list(edge) for edge in combinations(pattern_labels, 2)]
        )
        parts = [
            [f"h{part}{index:02d}" for index in range(part_size)] for part in range(7)
        ]
        host_labels = [vertex for part in parts for vertex in part]
        host_edges = [
            [left, right]
            for left_part, right_part in combinations(parts, 2)
            for left in left_part
            for right in right_part
        ]
        host = _canonical_graph(host_labels, host_edges)
        with pytest.raises(OperationDomainValidationError) as exc_info:
            subgraph_pattern_find(pattern, host)
        assert exc_info.value.errors()[0]["type"] == "graph.subgraph.search_bound"
        claim = SubgraphPatternFindResult(
            pattern=pattern, host=host, decision="DOES_NOT_EXIST", vertex_map=()
        )
        with pytest.raises(OperationResourceAdmissionError) as exc_info:
            verify_subgraph_pattern_find(claim)
        assert exc_info.value.errors()[0]["type"] == "graph.subgraph.search_bound"

    def test_embedding_checks_parent_deadline_after_final_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = {"now": 0.0}
        original_charge = OperationWorkLedger.charge

        def charge_and_expire(ledger: OperationWorkLedger, units: int = 1) -> None:
            original_charge(ledger, units)
            clock["now"] = 2.0

        monkeypatch.setattr(OperationWorkLedger, "charge", charge_and_expire)
        monkeypatch.setattr("jacobian._execution.time.monotonic", lambda: clock["now"])
        pattern = _canonical_graph(["p", "q"], [["p", "q"]])
        host = _canonical_graph(["a", "b"], [["a", "b"]])
        with request_execution(0.0):
            bind_request_deadline(1.0)
            with pytest.raises(OperationExecutionTimeoutError):
                subgraph_pattern_find(pattern, host)

    def test_rejects_pattern_larger_than_host(self) -> None:
        from jacobian.math.graphs.morphisms._models import (
            SubgraphPatternFindRequest,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_subgraph_pattern_find,
        )

        pat = _canonical_graph(["x", "y", "z"], [["x", "y"], ["y", "z"]])
        host = _canonical_graph(["a", "b"], [["a", "b"]])
        request = SubgraphPatternFindRequest(pattern=pat, host=host)
        with pytest.raises(OperationDomainValidationError):
            _compute_subgraph_pattern_find(request)

    def test_composes_with_canonical_graph(self) -> None:
        from jacobian.math.graphs.morphisms._models import SubgraphPatternFindRequest
        from jacobian.math.graphs.morphisms._tools import (
            _compute_subgraph_pattern_find,
        )
        from jacobian.math.graphs.operations import explicit_graph

        pat = explicit_graph(vertices=("x", "y"), edges=(("x", "y"),))
        host = explicit_graph(vertices=("a", "b", "c"), edges=(("a", "b"), ("b", "c")))
        result = _compute_subgraph_pattern_find(
            SubgraphPatternFindRequest(pattern=pat, host=host)
        )
        assert result.decision == "EXISTS"

    def test_cycle_result_rejects_unbounded_retained_labels(self) -> None:
        from jacobian.math.graphs.morphisms._models import (
            FixedLengthCycleRequest,
            FixedLengthCycleResult,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_fixed_length_cycle,
        )

        # An edgeless 20-vertex graph with one multi-megabyte NFC label fits
        # the canonical input limit, but the result echoes the graph and adds
        # the envelope; admission must reject before any search runs.
        huge = "v" * (6 * 1024 * 1024)
        labels = [huge] + [f"w{i}" for i in range(19)]
        g = _canonical_graph(labels, [])
        request = FixedLengthCycleRequest(graph=g, length=3)
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _compute_fixed_length_cycle(request)
        assert (
            exc_info.value.errors()[0]["type"]
            == "graph.morphism.retained_labels_exceed_bound"
        )
        forged = FixedLengthCycleResult(
            graph=g, decision="DOES_NOT_EXIST", length=3, cycle=()
        )
        assert not verify_fixed_length_cycle(forged)

    def test_negative_decision_is_structural_inside_request_domain(self) -> None:
        from jacobian.math.graphs.morphisms._models import (
            MORPHISM_MAX_VERTICES,
            SubgraphPatternFindRequest,
            SubgraphPatternFindResult,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_subgraph_pattern_find,
        )

        # An honest negative: a triangle pattern cannot embed in a path.
        pat = _canonical_graph(["x", "y", "z"], [["x", "y"], ["x", "z"], ["y", "z"]])
        host = _canonical_graph(["a", "b", "c"], [["a", "b"], ["b", "c"]])
        result = _compute_subgraph_pattern_find(
            SubgraphPatternFindRequest(pattern=pat, host=host),
        )
        assert result.decision == "DOES_NOT_EXIST"
        revalidated = SubgraphPatternFindResult(
            pattern=pat, host=host, decision=result.decision, vertex_map=()
        )
        assert revalidated.decision == "DOES_NOT_EXIST"
        assert revalidated.vertex_map == ()

        forged_existing = SubgraphPatternFindResult(
            pattern=_canonical_graph(["x", "y"], [["x", "y"]]),
            host=_canonical_graph(["a", "b", "c"], [["a", "b"], ["b", "c"]]),
            decision="DOES_NOT_EXIST",
            vertex_map=(),
        )
        assert not verify_subgraph_pattern_find(forged_existing)

        huge = "v" * (6 * 1024 * 1024)
        oversized_host = _canonical_graph(
            [huge, "w0", "w1"], [[huge, "w0"], ["w0", "w1"]]
        )
        oversized_pattern = _canonical_graph(
            ["p", "q", "r"], [["p", "q"], ["p", "r"], ["q", "r"]]
        )
        forged_oversized = SubgraphPatternFindResult(
            pattern=oversized_pattern,
            host=oversized_host,
            decision="DOES_NOT_EXIST",
            vertex_map=(),
        )
        assert not verify_subgraph_pattern_find(forged_oversized)

        edge_pattern = _canonical_graph(["p", "q"], [["p", "q"]])
        forged_positive = SubgraphPatternFindResult(
            pattern=edge_pattern,
            host=oversized_host,
            decision="EXISTS",
            vertex_map=(huge, "w0"),
        )
        assert not verify_subgraph_pattern_find(forged_positive)

        # Outside the bounded request domain (pattern over the vertex cap)
        # a negative conclusion is not exact and must be rejected.
        big_pat_labels = [f"p{i:02d}" for i in range(MORPHISM_MAX_VERTICES + 1)]
        host_labels = [f"h{i:02d}" for i in range(MORPHISM_MAX_VERTICES + 1)]
        big_pat = _canonical_graph(
            big_pat_labels,
            [[f"p{i:02d}", f"p{i + 1:02d}"] for i in range(MORPHISM_MAX_VERTICES)],
        )
        big_host = _canonical_graph(
            host_labels,
            [[f"h{i:02d}", f"h{i + 1:02d}"] for i in range(MORPHISM_MAX_VERTICES)],
        )
        forged = SubgraphPatternFindResult(
            pattern=big_pat, host=big_host, decision="DOES_NOT_EXIST", vertex_map=()
        )
        assert not verify_subgraph_pattern_find(forged)


class TestSubgraphPatternFindLabelCost:
    def test_long_shared_prefix_labels_decide_correctly(self) -> None:
        """Search work must be index work, not label-byte comparisons.

        Host labels share a long common prefix; lexicographic comparisons
        on such labels would multiply every assignment check by the label
        length and turn the admitted P(n,k) budget into an effectively
        unbounded run (review counterexample shape: matching pattern vs a
        host with fewer edges).
        """
        from jacobian.math.graphs.morphisms._models import (
            SubgraphPatternFindRequest,
            SubgraphPatternFindResult,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_subgraph_pattern_find,
        )

        prefix = "n" * 4096
        pat = _canonical_graph(
            tuple(f"{prefix}p{i}" for i in range(10)),
            [[f"{prefix}p{i}", f"{prefix}p{5 + i}"] for i in range(5)],
        )
        # Four disjoint edges only: no 5-edge matching exists.
        host = _canonical_graph(
            tuple(f"{prefix}h{i}" for i in range(10)),
            [
                [f"{prefix}h0", f"{prefix}h1"],
                [f"{prefix}h2", f"{prefix}h3"],
                [f"{prefix}h4", f"{prefix}h5"],
                [f"{prefix}h6", f"{prefix}h7"],
            ],
        )
        result = _compute_subgraph_pattern_find(
            SubgraphPatternFindRequest(pattern=pat, host=host),
        )
        assert result.decision == "DOES_NOT_EXIST"
        SubgraphPatternFindResult(
            pattern=pat, host=host, decision=result.decision, vertex_map=()
        )

        # The same host admits a 4-edge matching after dropping one edge.
        smaller_pattern = _canonical_graph(
            tuple(f"{prefix}q{i}" for i in range(8)),
            [[f"{prefix}q{i}", f"{prefix}q{4 + i}"] for i in range(4)],
        )
        found = _compute_subgraph_pattern_find(
            SubgraphPatternFindRequest(pattern=smaller_pattern, host=host),
        )
        assert found.decision == "EXISTS"


class TestSubgraphDegreeFiltering:
    def _complete(self, n: int) -> SimpleUndirectedGraph:
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        verts = tuple(f"{i:02d}" for i in range(1, n + 1))
        edges = tuple((a, b) for idx, a in enumerate(verts) for b in verts[idx + 1 :])
        return SimpleUndirectedGraph(vertices=verts, edges=edges)

    def test_degree_deficit_proves_complete_graph_has_no_embedding(self) -> None:
        """K10 cannot embed into K10 minus an edge."""
        from jacobian.math.graphs.morphisms._models import (
            SubgraphPatternFindRequest,
        )
        from jacobian.math.graphs.morphisms._tools import (
            _compute_subgraph_pattern_find,
        )
        from jacobian.math.graphs.values import SimpleUndirectedGraph

        host_edges = tuple(
            edge for edge in self._complete(10).edges if edge != ("01", "02")
        )
        host = SimpleUndirectedGraph(
            vertices=self._complete(10).vertices, edges=host_edges
        )
        request = SubgraphPatternFindRequest(pattern=self._complete(10), host=host)
        result = _compute_subgraph_pattern_find(request)
        assert result.decision == "DOES_NOT_EXIST"
