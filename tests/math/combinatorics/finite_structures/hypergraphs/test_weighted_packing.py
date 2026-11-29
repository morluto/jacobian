"""Defining-invariant tests for maximum-weight edge packings."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations
from math import lcm

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    EdgeWeight,
    FiniteHypergraph,
    WeightedPackingRequest,
    WeightedPackingResult,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs.operations import (
    maximum_edge_matching,
    maximum_weight_packing,
    verify_weighted_packing,
)


def _weight(edge_id: str, value: int) -> EdgeWeight:
    return EdgeWeight(
        edge_id=edge_id,
        weight=CanonicalRational.from_fraction(Fraction(value)),
    )


def _pack(
    vertices: list[str],
    edges: list[tuple[str, tuple[str, ...]]],
    weights: dict[str, int],
) -> WeightedPackingResult:
    hypergraph = FiniteHypergraph(
        vertices=tuple(vertices),
        edges=tuple((edge_id, members) for edge_id, members in edges),
    )
    return maximum_weight_packing(
        hypergraph,
        tuple(_weight(edge_id, weights[edge_id]) for edge_id, _ in edges),
    )


def _brute_force_optimum(
    edges: list[tuple[str, frozenset[str]]],
    weights: dict[str, Fraction],
) -> tuple[tuple[str, ...], Fraction]:
    """Reference optimum with the documented component-wise tie-break."""
    edge_sets = tuple(members for _, members in edges)
    names = tuple(edge_id for edge_id, _ in edges)
    remaining = set(range(len(edge_sets)))
    components: list[tuple[int, ...]] = []
    while remaining:
        component = {min(remaining)}
        frontier = list(component)
        remaining.difference_update(component)
        while frontier:
            current = frontier.pop()
            neighbors = {
                index for index in remaining if edge_sets[current] & edge_sets[index]
            }
            remaining.difference_update(neighbors)
            component.update(neighbors)
            frontier.extend(neighbors)
        components.append(tuple(sorted(component)))

    best_ids: list[str] = []
    best_weight = Fraction(0)
    for component_indices in components:
        local_best: tuple[str, ...] = ()
        local_weight = Fraction(0)
        for size in range(len(component_indices) + 1):
            for combo in combinations(component_indices, size):
                picked = [edge_sets[i] for i in combo]
                if any(
                    picked[left] & picked[right]
                    for left in range(len(picked))
                    for right in range(left + 1, len(picked))
                ):
                    continue
                total = sum((weights[names[i]] for i in combo), start=Fraction(0))
                ids = tuple(names[i] for i in combo)
                if total > local_weight or (total == local_weight and ids < local_best):
                    local_best, local_weight = ids, total
        best_ids.extend(local_best)
        best_weight += local_weight
    order = [edge_id for edge_id, _ in edges]
    return tuple(edge_id for edge_id in order if edge_id in set(best_ids)), best_weight


class TestWeightedPacking:
    def test_weight_beats_cardinality_on_nine_candidate_fixture(self) -> None:
        vertices = [
            "C:ux",
            "C:uy",
            "C:vx",
            "C:vy",
            "C:wx",
            "C:wy",
            "J:uv",
            "J:uw",
            "J:vw",
            "K:xy",
        ]
        edges: list[tuple[str, tuple[str, ...]]] = []
        for pair in ("uv", "uw", "vw"):
            left, right = pair
            edges.append((f"T_{pair}_x", (f"J:{pair}", f"C:{left}x", f"C:{right}x")))
            edges.append((f"T_{pair}_y", (f"J:{pair}", f"C:{left}y", f"C:{right}y")))
            edges.append(
                (
                    f"Q_{pair}_xy",
                    (
                        f"J:{pair}",
                        "K:xy",
                        f"C:{left}x",
                        f"C:{left}y",
                        f"C:{right}x",
                        f"C:{right}y",
                    ),
                )
            )
        weights = {
            edge_id: (5 if edge_id.startswith("Q_") else 2) for edge_id, _ in edges
        }
        result = _pack(vertices, edges, weights)
        assert result.total_weight.as_fraction() == Fraction(5)
        assert result.packing == ("Q_uv_xy",)
        hypergraph = FiniteHypergraph(
            vertices=tuple(vertices),
            edges=tuple((edge_id, members) for edge_id, members in edges),
        )
        assert maximum_edge_matching(hypergraph).count == 2

    def test_unit_weights_agree_with_cardinality(self) -> None:
        vertices = ["a", "b", "c", "d"]
        edges = [
            ("e1", ("a", "b", "c")),
            ("e2", ("b", "c", "d")),
            ("e3", ("a", "d")),
        ]
        result = _pack(vertices, edges, {edge_id: 1 for edge_id, _ in edges})
        hypergraph = FiniteHypergraph(
            vertices=tuple(vertices),
            edges=tuple((edge_id, members) for edge_id, members in edges),
        )
        assert result.total_weight.as_fraction() == Fraction(
            maximum_edge_matching(hypergraph).count
        )

    def test_zero_weights_excluded_by_tie_break(self) -> None:
        result = _pack(
            ["a", "b"],
            [("e1", ("a", "b")), ("e2", ("a",))],
            {"e1": 0, "e2": 0},
        )
        assert result.total_weight.as_fraction() == Fraction(0)
        assert result.packing == ()

    def test_empty_source(self) -> None:
        result = _pack(["a"], [], {})
        assert result.packing == ()
        assert result.total_weight.as_fraction() == Fraction(0)

    def test_duplicate_member_sets_conflict(self) -> None:
        result = _pack(
            ["a", "b"],
            [("e1", ("a", "b")), ("e2", ("a", "b"))],
            {"e1": 3, "e2": 5},
        )
        assert result.packing == ("e2",)
        assert result.total_weight.as_fraction() == Fraction(5)

    def test_exhaustive_small_instances_match_brute_force(self) -> None:
        vertices = ("a", "b", "c")
        pool = [
            frozenset(combo)
            for width in range(1, 4)
            for combo in combinations(vertices, width)
        ]
        weight_choices = (0, 1, 2)
        for mask in range(1 << len(pool)):
            family = [pool[index] for index in range(len(pool)) if mask & (1 << index)]
            edges = [
                (f"e{index}", tuple(sorted(members)))
                for index, members in enumerate(family)
            ]
            weight_pattern = {
                edge_id: weight_choices[(mask + index) % len(weight_choices)]
                for index, (edge_id, _) in enumerate(edges)
            }
            result = _pack(list(vertices), edges, weight_pattern)
            expected_ids, expected_weight = _brute_force_optimum(
                [(edge_id, frozenset(members)) for edge_id, members in edges],
                {edge_id: Fraction(value) for edge_id, value in weight_pattern.items()},
            )
            assert result.packing == expected_ids
            assert result.total_weight.as_fraction() == expected_weight

    def test_serialized_packing_claim_checks_witness_and_exact_weight(self) -> None:
        result = _pack(
            ["a", "b", "c"],
            [("e1", ("a", "b")), ("e2", ("b", "c"))],
            {"e1": 2, "e2": 3},
        )
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded == result
        assert verify_weighted_packing(decoded)

        for patch, diagnostic in (
            ({"total_weight": CanonicalRational(num=0, den=1)}, "selected weights"),
            (
                {
                    "packing": ("e1", "e2"),
                    "total_weight": CanonicalRational(num=5, den=1),
                },
                "pairwise disjoint",
            ),
        ):
            forged = result.model_copy(update=patch)
            with pytest.raises(ValidationError, match=diagnostic):
                type(result).model_validate_json(forged.model_dump_json())
            assert not verify_weighted_packing(forged)

    def test_verifier_enforces_canonical_optimum_tie_break(self) -> None:
        result = _pack(
            ["a"],
            [("e1", ("a",)), ("e2", ("a",))],
            {"e1": 1, "e2": 1},
        )
        assert result.packing == ("e1",)
        forged = result.model_dump(mode="json")
        forged["packing"] = ["e2"]
        claim = WeightedPackingResult.model_validate_json(json.dumps(forged))
        assert not verify_weighted_packing(claim)

    def test_request_rejects_partial_and_duplicate_weights(self) -> None:
        hypergraph = FiniteHypergraph(
            vertices=("a", "b"),
            edges=(("e1", ("a", "b")), ("e2", ("a",))),
        )
        with pytest.raises(ValidationError):
            WeightedPackingRequest(hypergraph=hypergraph, weights=(_weight("e1", 1),))
        with pytest.raises(ValidationError):
            WeightedPackingRequest(
                hypergraph=hypergraph,
                weights=(_weight("e1", 1), _weight("e1", 1), _weight("e2", 1)),
            )


def test_many_duplicate_supports_use_resource_states() -> None:
    edges: list[tuple[str, tuple[str, ...]]] = [
        (f"e{i:02d}", ("v",)) for i in range(21)
    ]
    result = _pack(["v"], edges, {name: 1 for name, _ in edges})
    assert result.packing == ("e00",)
    assert result.total_weight.as_fraction() == 1


def test_complete_k5_clique_candidates_keep_zero_weight_edges() -> None:
    vertices = [str(i) for i in range(5)]
    resources = [f"{i}{j}" for i, j in combinations(vertices, 2)]
    edges = []
    weights = {}
    for size in range(2, 6):
        for subset in combinations(vertices, size):
            name = "q" + "".join(subset)
            members = tuple(f"{i}{j}" for i, j in combinations(subset, 2))
            edges.append((name, members))
            weights[name] = len(members) - 1
    result = _pack(resources, edges, weights)
    assert result.total_weight.as_fraction() == 9
    assert result.packing == ("q01234",)


def test_resource_dp_retains_zero_weight_lexicographic_witness() -> None:
    # The zero-weight a may precede the positive c in the lexicographic winner.
    edges = [("a", ("x",)), ("b", ("x", "y")), ("c", ("y",))]
    edges += [(f"z{i:02d}", ("x", "y")) for i in range(20)]
    weights = {name: int(name == "c") for name, _ in edges}
    result = _pack(["x", "y"], edges, weights)
    assert result.packing == ("a", "c")
    assert result.total_weight.as_fraction() == 1


def test_disconnected_zero_weight_ties_follow_component_contract() -> None:
    result = _pack(["u", "v"], [("a", ("u",)), ("b", ("v",))], {"a": 0, "b": 1})
    assert result.packing == ("b",)
    assert result.total_weight.as_fraction() == 1


@pytest.mark.parametrize("size", (95, 160))
def test_weight_replay_shares_the_native_exact_height_bound(size: int) -> None:
    labels = tuple(f"v{index:03d}" for index in range(size))
    graph = FiniteHypergraph(
        vertices=labels, edges=tuple((label, (label,)) for label in labels)
    )
    multiple = lcm(*range(1, 161)) * 10**170
    # Any pair's common divisor divides the difference of its two indexes
    # and is coprime to the common multiple, so all denominators are coprime.
    denominators = tuple((index + 1) * multiple + 1 for index in range(size))
    weights = tuple(
        EdgeWeight(edge_id=label, weight=CanonicalRational(num=1, den=denominator))
        for label, denominator in zip(labels, denominators, strict=True)
    )
    if size == 95:
        result = maximum_weight_packing(graph, weights)
        assert result.packing == labels
        expected = sum(
            (Fraction(1, denominator) for denominator in denominators), Fraction()
        )
        assert result.total_weight.as_fraction() == expected
        assert (
            WeightedPackingResult.model_validate_json(result.model_dump_json())
            == result
        )
    else:
        with pytest.raises(
            OperationResourceAdmissionError, match="exact height envelope"
        ):
            maximum_weight_packing(graph, weights)
        with pytest.raises(ValidationError, match="exact height envelope"):
            WeightedPackingResult(
                hypergraph=graph,
                weights=weights,
                packing=labels,
                total_weight=CanonicalRational(num=0, den=1),
            )
        valid = maximum_weight_packing(
            graph, tuple(_weight(label, 1) for label in labels)
        )
        with pytest.raises(
            OperationResourceAdmissionError, match="exact height envelope"
        ):
            verify_weighted_packing(valid.model_copy(update={"weights": weights}))
