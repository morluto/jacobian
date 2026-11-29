"""Morphism-algebra slice (#3712): apply, compose, powers, iterates, lengths."""

from __future__ import annotations

from itertools import product

import pytest
from tests.error_assertions import error_code

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.logic.languages.words import (
    FiniteWord,
    WordMorphism,
    apply_morphism,
    compose_morphisms,
    iterate_morphism,
    morphism_image_lengths,
    morphism_power,
)
from jacobian.math.logic.languages.words._models import (
    MorphismApplyRequest,
    MorphismApplyResult,
    MorphismComposeRequest,
    MorphismImageLengthsRequest,
    MorphismImageLengthsResult,
    MorphismIterateRequest,
    MorphismPowerRequest,
)
from jacobian.math.logic.languages.words._tools import (
    compute_morphism_apply,
    compute_morphism_compose,
    compute_morphism_image_lengths,
    compute_morphism_iterate,
    compute_morphism_power,
)


def _fib() -> WordMorphism:
    return WordMorphism(
        source_alphabet=("a", "b"),
        target_alphabet=("a", "b"),
        images=(("a", "b"), ("a",)),
    )


def test_apply_known_answer() -> None:
    result = compute_morphism_apply(
        MorphismApplyRequest(
            morphism=_fib(),
            word=FiniteWord(alphabet=("a", "b"), letters=("a", "b")),
        )
    )
    assert result.image.letters == ("a", "b", "a")
    assert result.image.alphabet == ("a", "b")
    # Defining invariant: replay through the image map.
    assert result.image == apply_morphism(result.morphism, result.word)


def test_compose_known_answer() -> None:
    swap = WordMorphism(
        source_alphabet=("a", "b"),
        target_alphabet=("x", "y"),
        images=(("y",), ("x",)),
    )
    result = compute_morphism_compose(MorphismComposeRequest(first=_fib(), second=swap))
    assert result.composite.images == (("y", "x"), ("y",))
    assert result.composite.source_alphabet == ("a", "b")
    assert result.composite.target_alphabet == ("x", "y")
    # Composition replays through sequential application.
    word = FiniteWord(alphabet=("a", "b"), letters=("a", "b"))
    assert apply_morphism(result.composite, word) == apply_morphism(
        swap, apply_morphism(_fib(), word)
    )


def test_binary_powers_and_iterates_match_literal_substitution() -> None:
    alphabet = ("a", "b")
    images = [
        image for length in range(3) for image in product(alphabet, repeat=length)
    ]
    seeds = ((), ("a",), ("b",), ("b", "a"))
    for left, right in product(images, repeat=2):
        morphism = WordMorphism(
            source_alphabet=alphabet, target_alphabet=alphabet, images=(left, right)
        )
        rules = {"a": left, "b": right}
        expected = list(seeds)
        for depth in range(5):
            power = compute_morphism_power(
                MorphismPowerRequest(morphism=morphism, exponent=depth)
            )
            assert power.power.images == (expected[1], expected[2])
            for seed, letters in zip(seeds, expected, strict=True):
                word = FiniteWord(alphabet=alphabet, letters=seed)
                iterated = compute_morphism_iterate(
                    MorphismIterateRequest(morphism=morphism, word=word, steps=depth)
                )
                assert iterated.image == FiniteWord(alphabet=alphabet, letters=letters)
            expected = [
                tuple(child for symbol in word for child in rules[symbol])
                for word in expected
            ]


def test_erased_intermediate_and_unused_images_do_not_consume_output_budget() -> None:
    alphabet = ("a", "b", "c", "d")
    morphism = WordMorphism(
        source_alphabet=alphabet,
        target_alphabet=alphabet,
        images=(("b",) * 10_000, ("c",) * 10_000, (), ("d",)),
    )
    identity = morphism_power(morphism, 0)
    assert compose_morphisms(identity, morphism) == morphism
    assert morphism_power(morphism, 1) == morphism
    # The image of a has 100 million letters at depth two, all erased at depth three.
    seed = FiniteWord(alphabet=alphabet, letters=("a",))
    assert iterate_morphism(morphism, seed, 3).letters == ()
    assert morphism_power(morphism, 3).images == ((), (), (), ("d",))
    fixed = FiniteWord(alphabet=alphabet, letters=("d",))
    assert iterate_morphism(morphism, fixed, 2) == fixed


def test_iterate_checks_the_exact_finite_word_limit() -> None:
    alphabet = ("a", "b")
    morphism = WordMorphism(
        source_alphabet=alphabet,
        target_alphabet=alphabet,
        images=(("a",) * 500, ("b",)),
    )
    assert (
        iterate_morphism(
            morphism, FiniteWord(alphabet=alphabet, letters=("a",)), 1
        ).letters
        == ("a",) * 500
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        iterate_morphism(morphism, FiniteWord(alphabet=alphabet, letters=alphabet), 1)
    assert error_code(exc_info.value) == "word.morphism_iterate_budget"


def test_image_lengths_bound_to_source() -> None:
    result = compute_morphism_image_lengths(
        MorphismImageLengthsRequest(morphism=_fib())
    )
    assert result.lengths == (2, 1)
    assert result.total_length == 3
    assert result.max_length == 2
    assert morphism_image_lengths(_fib()) == (2, 1)


def test_apply_rejects_axis_mismatch() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        apply_morphism(_fib(), FiniteWord(alphabet=("x", "y"), letters=("x",)))
    assert error_code(exc_info.value) == "word.morphism_source_axis_mismatch"


def test_compose_rejects_middle_mismatch() -> None:
    other = WordMorphism(
        source_alphabet=("x", "y"),
        target_alphabet=("x", "y"),
        images=(("x",), ("y",)),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compose_morphisms(_fib(), other)
    assert error_code(exc_info.value) == "word.morphism_axis_mismatch"


def test_power_rejects_non_endomorphism() -> None:
    non_endo = WordMorphism(
        source_alphabet=("a", "b"),
        target_alphabet=("x", "y"),
        images=(("x",), ("y",)),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        morphism_power(non_endo, 2)
    assert error_code(exc_info.value) == "word.morphism_not_endomorphism"


def test_output_budget_is_resource_refusal() -> None:
    expanding = WordMorphism(
        source_alphabet=("a",),
        target_alphabet=("a",),
        images=(("a",) * 2,),
    )
    word = FiniteWord(alphabet=("a",), letters=("a",) * 500)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        apply_morphism(expanding, word)
    assert exc_info.value.errors()[0]["type"] == "word.morphism_output_budget"
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        iterate_morphism(expanding, FiniteWord(alphabet=("a",), letters=("a",)), 9)
    assert exc_info.value.errors()[0]["type"] == "word.morphism_iterate_budget"


def test_square_admits_exactly_the_morphism_image_limit() -> None:
    def morphism_with_tail(tail: tuple[str, ...]) -> WordMorphism:
        return WordMorphism(
            source_alphabet=("a", "b", "c"),
            target_alphabet=("a", "b", "c"),
            images=(("b",) * 100 + ("c",), ("b",) * 100, tail),
        )

    # Squaring sends a to 10,000 copies of b followed by the image of c.
    admitted = morphism_with_tail(())
    expected = (("b",) * 10_000, ("b",) * 10_000, ())
    assert morphism_power(admitted, 2).images == expected
    assert compose_morphisms(admitted, admitted).images == expected

    oversized = morphism_with_tail(("c",))
    with pytest.raises(OperationResourceAdmissionError) as power_error:
        morphism_power(oversized, 2)
    assert error_code(power_error.value) == "word.morphism_power_budget"
    with pytest.raises(OperationResourceAdmissionError) as compose_error:
        compose_morphisms(oversized, oversized)
    assert error_code(compose_error.value) == "word.composed_morphism_image_budget"


def test_serialized_apply_round_trip() -> None:
    from jacobian.canonical import encode_strict_json

    result = compute_morphism_apply(
        MorphismApplyRequest(
            morphism=_fib(),
            word=FiniteWord(alphabet=("a", "b"), letters=("a",)),
        )
    )
    restored = MorphismApplyResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json")), strict=True
    )
    assert restored == result


def test_serialized_lengths_reject_forged_axis() -> None:
    from pydantic import ValidationError

    from jacobian.canonical import encode_strict_json

    result = compute_morphism_image_lengths(
        MorphismImageLengthsRequest(morphism=_fib())
    )
    payload = result.model_dump(mode="json")
    payload["lengths"] = [1, 1]
    with pytest.raises(ValidationError):
        MorphismImageLengthsResult.model_validate_json(
            encode_strict_json(payload), strict=True
        )
