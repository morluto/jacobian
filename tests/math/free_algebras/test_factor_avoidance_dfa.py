"""Exact finite-factor language construction over free-generator alphabets."""

from itertools import product
from random import Random
from threading import Event

import pytest

from jacobian._execution import (
    OperationExecutionCancelledError,
    request_cancellation,
    request_checkpoint,
)
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.free_algebras import operations
from jacobian.math.free_algebras._models import FreeAlgebraFactorAvoidanceRequest
from jacobian.math.free_algebras.operations import factor_avoidance_dfa
from jacobian.math.logic.languages.regular.operations import dfa_run
from jacobian.math.logic.languages.regular.values import DFA


def _check_language(
    dfa: DFA,
    alphabet: tuple[str, ...],
    forbidden: tuple[tuple[str, ...], ...],
    max_length: int,
) -> None:
    assert dfa.alphabet is not None
    assert dfa.alphabet.symbols == alphabet
    for length in range(max_length + 1):
        for word in product(range(len(alphabet)), repeat=length):
            named = tuple(alphabet[i] for i in word)
            expected = not any(
                named[start : start + len(pattern)] == pattern
                for pattern in forbidden
                for start in range(len(named) - len(pattern) + 1)
            )
            assert dfa_run(dfa, word)[0] is expected, (forbidden, word)


def test_factor_avoidance_dfa_matches_direct_factor_search_and_round_trips() -> None:
    alphabet = ("y", "x")
    forbidden = (("x", "y"), ("y", "x", "y"))
    result = factor_avoidance_dfa(alphabet, forbidden)
    _check_language(DFA.model_validate(result.model_dump()), alphabet, forbidden, 6)


def test_empty_family_and_empty_pattern_have_exact_monoid_edges() -> None:
    full = factor_avoidance_dfa((), ())
    assert full.state_count == 1
    assert full.accepting_states == (0,)
    assert dfa_run(full, ())[0]

    empty = factor_avoidance_dfa(("x",), ((),))
    assert empty.state_count == 1
    assert empty.accepting_states == ()
    _check_language(empty, ("x",), ((),), 1)


def test_patterns_containing_another_forbidden_factor_are_removed() -> None:
    result = factor_avoidance_dfa(("x", "y"), (("x", "y", "x"), ("y",), ("y",)))
    assert result == factor_avoidance_dfa(("x", "y"), (("y",),))
    _check_language(result, ("x", "y"), (("y",),), 4)


def test_multiple_pattern_families_match_independent_membership_oracle() -> None:
    rng = Random(1889)
    alphabet = ("a", "b")
    candidates = [w for n in range(1, 4) for w in product(alphabet, repeat=n)]
    for _ in range(50):
        patterns = tuple(word for word in candidates if rng.randrange(4) == 0)
        _check_language(factor_avoidance_dfa(alphabet, patterns), alphabet, patterns, 5)


@pytest.mark.parametrize("phase", ["normalization", "transition construction"])
def test_factor_avoidance_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    cancel = Event()

    def checkpoint(stage: str) -> None:
        if phase in stage:
            cancel.set()
        request_checkpoint(stage)

    monkeypatch.setattr(operations, "request_checkpoint", checkpoint)
    with (
        request_cancellation(cancel),
        pytest.raises(OperationExecutionCancelledError, match=phase),
    ):
        factor_avoidance_dfa(("x",), tuple(("x",) * i for i in range(1, 21)))


def test_factor_family_rejects_dfa_larger_than_shared_carrier() -> None:
    accepted = factor_avoidance_dfa(("x",), (("x",) * 63,))
    assert accepted.state_count == 64

    request = FreeAlgebraFactorAvoidanceRequest(
        alphabet=("x",), forbidden_factors=(("x",) * 64,)
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        factor_avoidance_dfa(request.alphabet, request.forbidden_factors)
    assert (
        exc_info.value.errors()[0]["type"]
        == "free_algebra.factor_avoidance_state_bound"
    )


def test_prefix_state_preflight_accounts_for_shared_pattern_prefixes() -> None:
    alphabet = tuple(f"g{index:02}" for index in range(26))
    shared_prefix = alphabet[:3]
    patterns = tuple((*shared_prefix, letter) for letter in alphabet)
    result = factor_avoidance_dfa(alphabet, patterns)
    assert result.state_count == 5
