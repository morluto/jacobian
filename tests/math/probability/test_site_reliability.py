"""Exact site reliability: /#1688 (undirected bond reliability already existed)."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.probability import _site_reliability as site_module
from jacobian.math.probability._site_reliability import (
    SITE_CONNECTION_PROBABILITY_OPERATION,
    GraphSiteReliabilityResult,
    GraphSiteReliabilitySource,
    SiteReliabilityVertexProbability,
    compute_site_connection_probability,
)


def _probability(value: Fraction) -> CanonicalRational:
    return CanonicalRational(num=value.numerator, den=value.denominator)


def _source(
    vertices: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
    probabilities: tuple[Fraction, ...],
    terminals: tuple[str, str],
) -> GraphSiteReliabilitySource:
    return GraphSiteReliabilitySource(
        graph=SimpleUndirectedGraph(vertices=vertices, edges=edges),
        vertex_probabilities=tuple(
            SiteReliabilityVertexProbability(
                vertex=vertex, open_probability=_probability(probability)
            )
            for vertex, probability in zip(vertices, probabilities, strict=True)
        ),
        terminals=terminals,
    )


def _expected_states(
    vertices: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
    probabilities: tuple[Fraction, ...],
    terminals: tuple[str, str],
) -> dict[tuple[str, ...], tuple[Fraction, bool]]:
    states = {}
    for bits in product((False, True), repeat=len(vertices)):
        opened = tuple(v for v, b in zip(vertices, bits, strict=True) if b)
        mass = Fraction(1)
        for bit, probability in zip(bits, probabilities, strict=True):
            mass *= probability if bit else 1 - probability
        if not set(terminals).issubset(opened):
            states[opened] = (mass, False)
            continue
        adjacency: dict[str, set[str]] = {vertex: set() for vertex in opened}
        for left, right in edges:
            if left in adjacency and right in adjacency:
                adjacency[left].add(right)
                adjacency[right].add(left)
        seen = {terminals[0]}
        pending = [terminals[0]]
        while pending:
            vertex = pending.pop()
            for neighbor in adjacency[vertex] - seen:
                seen.add(neighbor)
                pending.append(neighbor)
        states[opened] = (mass, terminals[1] in seen)
    return states


def test_two_vertex_path_requires_both_terminals_open() -> None:
    """A single edge needs both endpoints open, giving p^2."""
    result = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 2), Fraction(1, 2)), ("a", "b"))
    )
    assert result.connection_probability.as_fraction() == Fraction(1, 4)
    assert result.visited_states == 4


def test_both_terminals_must_be_open() -> None:
    """A terminal with zero open probability disconnects the pair."""
    result = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1), Fraction(0)), ("a", "b"))
    )
    assert result.connection_probability.as_fraction() == Fraction(0)


def test_isolation_vertex_cannot_connect() -> None:
    """An isolated third vertex never affects the terminal event."""
    result = compute_site_connection_probability(
        _source(
            ("a", "b", "z"),
            (("a", "b"),),
            (Fraction(1), Fraction(1), Fraction(1, 2)),
            ("a", "b"),
        )
    )
    assert result.connection_probability.as_fraction() == Fraction(1)
    assert result.visited_states == 8


def test_open_induced_subgraph_uses_only_open_vertices() -> None:
    """A path a-b-c connects only when b is open; otherwise it cannot."""
    result = compute_site_connection_probability(
        _source(
            ("a", "b", "c"),
            (("a", "b"), ("b", "c")),
            (Fraction(1), Fraction(1, 2), Fraction(1)),
            ("a", "c"),
        )
    )
    # a and c are certain to be open; success needs b open too.
    assert result.connection_probability.as_fraction() == Fraction(1, 2)


def test_high_height_inputs_are_admitted_by_the_complete_result_carrier() -> None:
    """Five 128-digit factors exceed the old 512-digit late validator cap."""
    denominator = 10**128 - 1
    result = compute_site_connection_probability(
        _source(
            tuple("v" + str(index) for index in range(5)),
            tuple(("v" + str(index), "v" + str(index + 1)) for index in range(4)),
            (Fraction(1, denominator),) * 5,
            ("v0", "v4"),
        )
    )
    assert result.visited_states == 32
    assert (
        result.states[-1].state_probability.as_fraction()
        == result.connection_probability.as_fraction()
        == Fraction(1, denominator**5)
    )
    assert all(state.state_probability.as_fraction() >= 0 for state in result.states)


def test_long_labels_are_admitted_without_native_json_size_estimation() -> None:
    """Native admission charges retained labels without a transport byte budget."""
    label_prefix = "\U0001f600" * 100_000
    vertices = tuple(sorted(f"{label_prefix}{index}" for index in range(2)))
    result = compute_site_connection_probability(
        _source(
            vertices,
            (),
            (Fraction(1, 2),) * len(vertices),
            (vertices[0], vertices[1]),
        )
    )
    assert result.visited_states == 1 << len(vertices)
    assert result.source.graph.vertices == vertices


def test_repeated_state_labels_are_charged_in_the_ledger_bound() -> None:
    """A 12-vertex powerset repeats each long label in 2,048 rows."""
    label_prefix = "\U0001f600" * 100_000
    vertices = tuple(sorted(f"{label_prefix}{index}" for index in range(12)))
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_site_connection_probability(
            _source(
                vertices,
                (),
                (Fraction(1, 2),) * len(vertices),
                (vertices[0], vertices[1]),
            )
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.site_reliability.output_bound"
    )


def test_terminal_order_does_not_change_the_result() -> None:
    """The event is symmetric in its two terminals."""
    forward = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 3), Fraction(1, 3)), ("a", "b"))
    )
    reverse = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 3), Fraction(1, 3)), ("b", "a"))
    )
    assert forward.connection_probability == reverse.connection_probability


def test_declared_vertex_axis_is_authoritative() -> None:
    source = _source(
        ("b", "a"), (("a", "b"),), (Fraction(1, 2), Fraction(1, 3)), ("b", "a")
    )
    result = compute_site_connection_probability(source)
    assert result.states[1].open_vertices == ("b",)
    assert result.states[1].state_probability.as_fraction() == Fraction(1, 3)


def test_forged_site_state_subset_is_rejected_after_json_round_trip() -> None:
    result = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 2),) * 2, ("a", "b"))
    )
    for wrong in (["b"], ["z"]):
        payload = result.model_dump(mode="json")
        payload["states"][1]["open_vertices"] = wrong
        with pytest.raises(ValidationError, match="state vertices"):
            GraphSiteReliabilityResult.model_validate_json(
                encode_strict_json(payload), strict=True
            )


def test_site_resource_bound_uses_resource_admission_error() -> None:
    vertices = tuple(sorted(f"v{index}" for index in range(12)))
    edges = tuple(
        (left, right)
        for index, left in enumerate(vertices)
        for right in vertices[index + 1 :]
    )
    with pytest.raises(OperationResourceAdmissionError):
        compute_site_connection_probability(
            _source(
                vertices,
                edges,
                (Fraction(1, 2),) * len(vertices),
                ("v0", "v1"),
            )
        )


def test_complete_k8_is_admitted_by_the_actual_work_bound() -> None:
    vertices = tuple(f"v{index}" for index in range(8))
    edges = tuple(
        (left, right)
        for index, left in enumerate(vertices)
        for right in vertices[index + 1 :]
    )
    result = compute_site_connection_probability(
        _source(
            vertices,
            edges,
            (Fraction(1, 2),) * len(vertices),
            ("v0", "v1"),
        )
    )
    assert result.visited_states == 1 << len(vertices)
    assert result.connection_probability.as_fraction() == Fraction(1, 4)


def test_site_vertex_bound_is_owned_by_operation_admission() -> None:
    vertices = tuple(sorted(f"v{index}" for index in range(13)))
    source = _source(
        vertices,
        (),
        (Fraction(1, 2),) * len(vertices),
        ("v0", "v1"),
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_site_connection_probability(source)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.site_reliability.vertex_bound"
    )


def test_site_ledger_allocation_is_admitted_before_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(site_module, "MAX_SITE_RELIABILITY_LEDGER_UNITS", 1)
    source = _source(
        ("a", "b"),
        (("a", "b"),),
        (Fraction(1, 2), Fraction(1, 2)),
        ("a", "b"),
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_site_connection_probability(source)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.site_reliability.output_bound"
    )


def test_site_ledger_charges_every_retained_source_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copied vertex labels in probabilities and terminals count toward allocation."""

    monkeypatch.setattr(site_module, "MAX_SITE_RELIABILITY_LEDGER_UNITS", 50_000)
    left = "a" * 10_000
    right = "b" * 10_000
    source = _source((left, right), (), (Fraction(1, 2),) * 2, (left, right))
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_site_connection_probability(source)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.site_reliability.output_bound"
    )


def test_matches_independent_brute_force() -> None:
    """Several small graphs agree with an independent vertex-subset enumeration."""
    cases = (
        (
            ("a", "b", "c"),
            (("a", "b"), ("b", "c")),
            (Fraction(1, 3), Fraction(2, 5), Fraction(1, 7)),
            ("a", "c"),
        ),
        (
            ("a", "b", "c", "d"),
            (("a", "b"), ("b", "c"), ("c", "d")),
            (Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1, 5)),
            ("a", "d"),
        ),
        (("a", "b", "c"), (("a", "b"), ("b", "c")), (Fraction(1, 2),) * 3, ("a", "c")),
        (
            ("a", "b", "c", "d"),
            (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")),
            (Fraction(1, 4), Fraction(3, 4), Fraction(1, 2), Fraction(2, 3)),
            ("a", "d"),
        ),
    )
    for vertices, edges, probabilities, terminals in cases:
        result = compute_site_connection_probability(
            _source(vertices, edges, probabilities, terminals)
        )
        expected = _expected_states(vertices, edges, probabilities, terminals)
        assert result.visited_states == len(result.states) == len(expected)
        assert [row.state_index for row in result.states] == list(range(len(expected)))
        assert {
            row.open_vertices: (
                row.state_probability.as_fraction(),
                row.terminals_connected,
            )
            for row in result.states
        } == expected
        assert sum(mass for mass, _ in expected.values()) == 1
        assert result.connection_probability.as_fraction() == sum(
            mass for mass, connected in expected.values() if connected
        )


@pytest.mark.parametrize("terminals", [("a", "a"), ("a", "missing")])
def test_duplicate_or_unknown_terminals_are_rejected(
    terminals: tuple[str, str],
) -> None:
    """Terminals must be two distinct declared graph vertices."""
    with pytest.raises(ValidationError):
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 2),) * 2, terminals)


def test_probability_outside_unit_interval_is_rejected() -> None:
    """Component probabilities must lie in [0, 1]."""
    with pytest.raises(OperationDomainValidationError):
        compute_site_connection_probability(
            _source(
                ("a", "b"), (("a", "b"),), (Fraction(3, 2), Fraction(1, 2)), ("a", "b")
            )
        )


def test_result_round_trips_through_strict_json() -> None:
    """The complete ledger survives strict JSON serialization unchanged."""
    result = compute_site_connection_probability(
        _source(("a", "b"), (("a", "b"),), (Fraction(1, 2), Fraction(1, 3)), ("a", "b"))
    )
    restored = GraphSiteReliabilityResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json")), strict=True
    )
    assert restored == result


def test_published_site_example_states_axis_and_terminal_preconditions() -> None:
    description = SITE_CONNECTION_PROBABILITY_OPERATION.examples[0].description
    assert "p^2 = 1/4" in description
    assert "vertex axis" in description
    assert "distinct declared vertices" in description
