import json
from fractions import Fraction

from jacobian._exact import CanonicalRational
from jacobian.math.affine_semigroups import (
    AffineConfiguration,
    construct,
    fiber_graph,
    markov_basis,
)
from jacobian.math.affine_semigroups._tools import TOOLS
from jacobian.math.affine_semigroups.graver import graver_basis
from jacobian.math.affine_semigroups.graver_models import (
    IntegerConfigurationMarkovBasisRequest,
)
from jacobian.math.matrices.values import IntegerMatrix


def _configuration(weights: tuple[int, ...]) -> IntegerMatrix:
    return IntegerMatrix.model_validate({"entries": [list(weights)]})


def test_markov_basis_has_distinct_global_contract_and_exact_moves() -> None:
    configuration = _configuration((1, 2, 3))
    result = markov_basis(configuration)
    assert result.moves == graver_basis(configuration).vectors
    assert (
        result.property == "GENERATES_TORIC_IDEAL_AND_CONNECTS_EVERY_NONNEGATIVE_FIBER"
    )
    assert result.construction == "COMPLETE_GRAVER_BASIS"


def test_returned_moves_connect_every_small_materialized_fiber() -> None:
    configuration = _configuration((1, 2, 3))
    labeled = AffineConfiguration(
        row_labels=("degree",),
        generator_labels=("a", "b", "c"),
        entries=((1, 2, 3),),
    )
    semigroup = construct(labeled, (CanonicalRational.from_fraction(Fraction(1)),))
    moves = markov_basis(configuration).moves
    for target in range(16):
        graph = fiber_graph(semigroup, (target,), moves)
        fiber = {
            (target - 2 * b - 3 * c, b, c)
            for c in range(target // 3 + 1)
            for b in range((target - 3 * c) // 2 + 1)
        }
        assert graph.vertices == tuple(sorted(fiber))
        assert graph.components == (tuple(range(len(fiber))),)
        reached = {min(fiber)}
        frontier = list(reached)
        while frontier:
            current = frontier.pop()
            for move in moves:
                for sign in (-1, 1):
                    neighbour = tuple(
                        value + sign * delta
                        for value, delta in zip(current, move, strict=True)
                    )
                    if neighbour in fiber and neighbour not in reached:
                        reached.add(neighbour)
                        frontier.append(neighbour)
        assert reached == fiber


def test_markov_operation_example_round_trips_through_serialization() -> None:
    tool = next(
        candidate
        for candidate in TOOLS
        if candidate.operation_id == "integer_configuration.markov_basis.compute"
    )
    request = IntegerConfigurationMarkovBasisRequest.model_validate_json(
        json.dumps(tool.examples[0].input)
    )
    result = tool.run(request)
    restored = tool.result_type.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored == markov_basis(_configuration((1, 2, 3)))
