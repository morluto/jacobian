"""Free-algebra work limits and producer-consumer boundaries."""

from __future__ import annotations

from itertools import islice, product

import pytest
from tests.error_assertions import error_code
from tests.math.free_algebras._polynomials import distinct_words
from tests.math.free_algebras._polynomials import polynomial as _polynomial

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.free_algebras import (
    compare_words,
    power_word,
    reverse_polynomial_antiautomorphism,
)
from jacobian.math.free_algebras._models import (
    FreeAlgebraCanonicalWordPairRequest,
    FreeAlgebraWord,
    FreeAlgebraWordPairRequest,
)
from jacobian.math.free_algebras._tools import TOOLS
from jacobian.math.free_algebras.commutator import operations as commutators
from jacobian.math.free_algebras.operations import add


def test_identical_operands_skip_the_convolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_convolution(*_args: object) -> None:
        raise AssertionError("identical operands should skip all 4096 term pairs")

    monkeypatch.setattr(commutators, "_commutator_numerators", unexpected_convolution)
    dense = _polynomial(
        ("x", "y"),
        dict.fromkeys(distinct_words(("x", "y"), 64, min_length=3), 1),
    )
    assert commutators.commutator(dense, dense).commutator.is_zero


def test_forced_same_word_cancellation_is_not_charged_a_coefficient() -> None:
    """Distinct operands whose concatenations coincide cancel exactly."""
    left = _polynomial(("x",), {("x",): 10**63})
    right = _polynomial(("x",), {("x",): 10**63 - 1})

    result = commutators.commutator(left, right)

    assert result.commutator.terms == ()


def test_a_genuine_oversized_contribution_is_still_refused() -> None:
    left = _polynomial(("x", "y"), {("x",): 10**63})
    right = _polynomial(("x", "y"), {("y",): 10**63})

    with pytest.raises(OperationResourceAdmissionError) as error:
        commutators.commutator(left, right)

    assert (
        error.value.errors()[0]["type"] == "free_algebra.commutator.coefficient_growth"
    )


def test_word_comparison_admits_the_canonical_value_range() -> None:
    """A 64-letter word produced by a power must compare through the catalog.

    ``compare_words`` is a non-growing consumer; the published pair request
    applied the 32-letter *source* bound, so a producer's own output could not
    be compared.
    """
    source = FreeAlgebraWord(alphabet=("x",), letters=("x",))
    powered = power_word(source, 64).power

    assert powered.letters == ("x",) * 64
    native = compare_words(powered, source)
    assert native.comparison == 1

    request = FreeAlgebraCanonicalWordPairRequest(left=powered, right=source)
    tool = next(
        item for item in TOOLS if item.operation_id == "free_word.order.compare"
    )

    assert tool.request_type is FreeAlgebraCanonicalWordPairRequest
    assert tool.run(request) == native
    with pytest.raises(ValueError) as exc_info:
        FreeAlgebraCanonicalWordPairRequest(
            left=source.model_copy(update={"letters": ("x",) * 65}),
            right=source,
        )
    assert error_code(exc_info.value) == "free_algebra.word_value_length"
    # The concatenating operations keep the source-word bound.
    with pytest.raises(ValueError) as exc_info:
        FreeAlgebraWordPairRequest(
            left=source.model_copy(update={"letters": ("x",) * 33}), right=source
        )
    assert error_code(exc_info.value) == "free_algebra.word_source_length"


def test_addition_description_advertises_the_value_word_bound() -> None:
    """Multiplication results are 64-letter words and addition admits them."""
    description = next(
        item.description
        for item in TOOLS
        if item.operation_id == "free_algebra.polynomial.add.compute"
    )

    assert "word length at most 32" not in description
    assert "word length at most 64" in description
    long_word = _polynomial(("x",), {("x",) * 64: 1})
    zero = _polynomial(("x",), {})
    assert add(long_word, zero).terms == long_word.terms


def test_reversal_admits_dense_support_over_ten_generators() -> None:
    # Charging an alphabet scan per letter used to reject this shape.
    alphabet = tuple("abcdefghij")
    words = [
        prefix + ("j",) * 5 for prefix in islice(product(alphabet, repeat=4), 4096)
    ]
    value = _polynomial(alphabet, dict.fromkeys(words, 1))

    result = reverse_polynomial_antiautomorphism(value)

    assert [term.word for term in result.terms] == sorted(
        (word[::-1] for word in words), reverse=True
    )
