"""Exact hyperedge bond reliability on finite simple hypergraphs (#1688)."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from time import monotonic

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    OperationExecutionTimeoutError,
    request_execution,
)
from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
)
from jacobian.math.probability import (
    _hypergraph_bond_reliability as hypergraph_reliability_module,
)
from jacobian.math.probability._hypergraph_bond_reliability import (
    HYPERGRAPH_BOND_CONNECTION_PROBABILITY_OPERATION,
    HyperedgeOpenProbability,
    HypergraphBondConnectionProbabilityResult,
    HypergraphBondReliabilitySource,
    compute_hypergraph_bond_connection_probability,
)


def _probability(value: Fraction) -> CanonicalRational:
    return CanonicalRational(num=value.numerator, den=value.denominator)


def _source(
    vertices: tuple[str, ...],
    edges: tuple[tuple[str, tuple[str, ...]], ...],
    probabilities: dict[str, Fraction],
    terminals: tuple[str, str],
) -> HypergraphBondReliabilitySource:
    hypergraph = FiniteHypergraph(vertices=vertices, edges=edges)
    return HypergraphBondReliabilitySource(
        hypergraph=hypergraph,
        hyperedge_probabilities=tuple(
            HyperedgeOpenProbability(
                hyperedge_id=edge_id,
                open_probability=_probability(probabilities[edge_id]),
            )
            for edge_id, _ in hypergraph.edges
        ),
        terminals=terminals,
    )


def _expected_states(
    edges: tuple[tuple[str, tuple[str, ...]], ...],
    probabilities: dict[str, Fraction],
    terminals: tuple[str, str],
) -> dict[tuple[str, ...], tuple[Fraction, bool]]:
    states = {}
    for bits in product((False, True), repeat=len(edges)):
        opened = tuple(name for (name, _), bit in zip(edges, bits, strict=True) if bit)
        open_members = [set(members) for name, members in edges if name in opened]
        mass = Fraction(1)
        for name, probability in probabilities.items():
            mass *= probability if name in opened else 1 - probability
        reached = {terminals[0]}
        changed = True
        while changed:
            changed = False
            for members in open_members:
                if members & reached and not members <= reached:
                    reached |= members
                    changed = True
        states[opened] = (mass, terminals[1] in reached)
    return states


def test_chain_through_a_shared_vertex_connects() -> None:
    """a-b and b-d connect a to d only when both hyperedges are open."""
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b", "d"),
            (("ab", ("a", "b")), ("bd", ("b", "d"))),
            {"ab": Fraction(1, 2), "bd": Fraction(1, 2)},
            ("a", "d"),
        )
    )
    assert result.connection_probability.as_fraction() == Fraction(1, 4)
    assert result.connectivity_convention == "INCIDENCE_GRAPH_CHAIN"


def test_high_height_inputs_are_admitted_by_the_complete_result_carrier() -> None:
    """Five 128-digit factors exceed the old 512-digit late validator cap."""
    denominator = 10**128 - 1
    vertices = tuple("v" + str(index) for index in range(6))
    edges = tuple(
        ("e" + str(index), ("v" + str(index), "v" + str(index + 1)))
        for index in range(5)
    )
    result = compute_hypergraph_bond_connection_probability(
        _source(
            vertices,
            edges,
            {edge_id: Fraction(1, denominator) for edge_id, _ in edges},
            ("v0", "v5"),
        )
    )
    assert result.visited_states == 32
    assert (
        result.states[-1].state_probability.as_fraction()
        == result.connection_probability.as_fraction()
        == Fraction(1, denominator**5)
    )


def test_disjoint_open_hyperedges_do_not_connect() -> None:
    """Overlapping vertex sets are required for a chain, not mere disjointness."""
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b", "c", "d"),
            (("ab", ("a", "b")), ("cd", ("c", "d"))),
            {"ab": Fraction(1), "cd": Fraction(1)},
            ("a", "d"),
        )
    )
    assert result.connection_probability.as_fraction() == Fraction(0)


def test_clique_expansion_would_differ_and_is_not_used() -> None:
    """Incidence-chain connectivity is not the clique-expansion convention.

    Hyperedge {a, b, c} alone does not connect a and d under either convention,
    but it also does not imply every pair inside it becomes a separate bond in
    the state ledger; the ledger records open hyperedges, not expanded pairs.
    """
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b", "c"),
            (("abc", ("a", "b", "c")),),
            {"abc": Fraction(1, 2)},
            ("a", "b"),
        )
    )
    # One open hyperedge already joins both terminals.
    assert result.connection_probability.as_fraction() == Fraction(1, 2)
    assert result.states[1].open_hyperedge_ids == ("abc",)


def test_three_hyperedges_form_a_chain_in_order() -> None:
    """Connectivity propagates transitively across a chain of three hyperedges."""
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b", "c", "d"),
            (("ab", ("a", "b")), ("bc", ("b", "c")), ("cd", ("c", "d"))),
            {"ab": Fraction(1), "bc": Fraction(1), "cd": Fraction(1)},
            ("a", "d"),
        )
    )
    assert result.connection_probability.as_fraction() == Fraction(1)


def test_matches_independent_brute_force() -> None:
    """Several small hypergraphs agree with an independent subset enumeration."""
    cases = (
        (
            ("a", "b", "c"),
            (("ab", ("a", "b")), ("bc", ("b", "c"))),
            {"ab": Fraction(1, 3), "bc": Fraction(2, 5)},
            ("a", "c"),
        ),
        (("a", "b"), (("ab", ("a", "b")),), {"ab": Fraction(1, 4)}, ("a", "b")),
        (
            ("a", "b", "c", "d"),
            (("ab", ("a", "b")), ("bc", ("b", "c")), ("cd", ("c", "d"))),
            {"ab": Fraction(1, 3), "bc": Fraction(1, 2), "cd": Fraction(2, 3)},
            ("a", "d"),
        ),
        (
            ("a", "b", "c"),
            (("ac", ("a", "c")), ("bc", ("b", "c")), ("abc", ("a", "b", "c"))),
            {"ac": Fraction(1, 2), "bc": Fraction(1, 3), "abc": Fraction(1, 5)},
            ("a", "b"),
        ),
    )
    for vertices, edges, probabilities, terminals in cases:
        result = compute_hypergraph_bond_connection_probability(
            _source(vertices, edges, probabilities, terminals)
        )
        expected = _expected_states(edges, probabilities, terminals)
        assert result.visited_states == len(result.states) == len(expected)
        assert [row.state_index for row in result.states] == list(range(len(expected)))
        assert {
            row.open_hyperedge_ids: (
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
    """Terminals must be two distinct declared vertices of the hypergraph."""
    with pytest.raises(ValidationError):
        _source(("a", "b"), (("ab", ("a", "b")),), {"ab": Fraction(1, 2)}, terminals)


def test_probability_outside_unit_interval_is_rejected() -> None:
    """Component probabilities must lie in [0, 1]."""
    with pytest.raises(OperationDomainValidationError):
        compute_hypergraph_bond_connection_probability(
            _source(
                ("a", "b"), (("ab", ("a", "b")),), {"ab": Fraction(3, 2)}, ("a", "b")
            )
        )


def test_result_round_trips_through_strict_json() -> None:
    """The complete ledger survives strict JSON serialization unchanged."""
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b"),
            (("ab", ("a", "b")),),
            {"ab": Fraction(1, 2)},
            ("a", "b"),
        )
    )
    restored = HypergraphBondConnectionProbabilityResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json")), strict=True
    )
    assert restored == result


def test_forged_hyperedge_state_ids_are_rejected_after_json_round_trip() -> None:
    result = compute_hypergraph_bond_connection_probability(
        _source(
            ("a", "b"),
            (("ab", ("a", "b")),),
            {"ab": Fraction(1, 2)},
            ("a", "b"),
        )
    )
    for wrong in ([], ["unknown"]):
        payload = result.model_dump(mode="json")
        payload["states"][1]["open_hyperedge_ids"] = wrong
        with pytest.raises(ValidationError, match="state IDs"):
            HypergraphBondConnectionProbabilityResult.model_validate_json(
                encode_strict_json(payload), strict=True
            )


def test_hyperedge_bound_is_owned_by_operation_admission() -> None:
    vertices = tuple(f"v{index}" for index in range(14))
    edges = tuple((f"e{index}", (f"v{index}", f"v{index + 1}")) for index in range(13))
    source = _source(
        vertices,
        edges,
        {edge_id: Fraction(1, 2) for edge_id, _ in edges},
        ("v0", "v1"),
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_hypergraph_bond_connection_probability(source)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.hypergraph_reliability.hyperedge_bound"
    )


def test_isolated_declared_vertices_are_charged_as_retained_source_only() -> None:
    vertices = tuple(f"v{index}" for index in range(25))
    source = _source(
        vertices,
        (("edge", ("v0", "v1")),),
        {"edge": Fraction(1, 2)},
        ("v0", "v1"),
    )
    result = compute_hypergraph_bond_connection_probability(source)
    assert result.visited_states == 2
    assert result.connection_probability.as_fraction() == Fraction(1, 2)
    assert result.source.hypergraph.vertices == vertices


def test_hypergraph_ledger_allocation_is_admitted_before_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hypergraph_reliability_module,
        "MAX_HYPERGRAPH_RELIABILITY_LEDGER_UNITS",
        1,
    )
    source = _source(
        ("a", "b"),
        (("ab", ("a", "b")),),
        {"ab": Fraction(1, 2)},
        ("a", "b"),
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_hypergraph_bond_connection_probability(source)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.hypergraph_reliability.output_bound"
    )


@pytest.mark.parametrize("count", [3, 12])
def test_hypergraph_enumeration_observes_an_expired_deadline(count: int) -> None:
    vertices = tuple(f"v{i}" for i in range(count + 1))
    edges = tuple((f"e{i}", (vertices[i], vertices[i + 1])) for i in range(count))
    source = _source(
        vertices,
        edges,
        {key: Fraction(1, 2) for key, _ in edges},
        (vertices[0], vertices[-1]),
    )
    with (
        request_execution(monotonic(), outer_deadline=monotonic() - 1),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        compute_hypergraph_bond_connection_probability(source)


def test_empty_hyperedges_are_rejected_by_the_reliability_contract() -> None:
    with pytest.raises(ValidationError, match="nonempty"):
        _source(
            ("a", "b"),
            (("empty", ()),),
            {"empty": Fraction(1, 2)},
            ("a", "b"),
        )


def test_duplicate_hyperedge_vertex_sets_are_rejected_by_the_reliability_contract() -> (
    None
):
    with pytest.raises(ValidationError, match="distinct vertex sets"):
        _source(
            ("a", "b"),
            (("first", ("a", "b")), ("second", ("a", "b"))),
            {"first": Fraction(1, 2), "second": Fraction(1, 2)},
            ("a", "b"),
        )


def test_published_hypergraph_example_states_axis_and_terminal_preconditions() -> None:
    example = HYPERGRAPH_BOND_CONNECTION_PROBABILITY_OPERATION.examples[0]
    description = example.description
    assert "ab and bd" in description
    assert "hyperedge axis" in description
    assert "distinct declared vertices" in description
