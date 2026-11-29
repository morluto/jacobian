"""Additive profile verification distinguishes failure from disagreement."""

import pytest

from jacobian.math.combinatorics.additive import operations
from jacobian.math.combinatorics.additive._models import FiniteIntegerSet


@pytest.mark.parametrize(
    "operation",
    [
        "representation_profile",
        "additive_energy",
        "sumset_cardinality",
        "direct_sum_predicate",
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("backend"),
        ValueError("backend"),
        TypeError("backend"),
        MemoryError("backend"),
        TimeoutError("backend"),
    ],
)
def test_verifier_preserves_execution_failure(
    monkeypatch: pytest.MonkeyPatch, operation: str, error: Exception
) -> None:
    source = FiniteIntegerSet(elements=(0, 1))
    args = (
        (3, source, source) if operation == "direct_sum_predicate" else (source, source)
    )
    claim = getattr(operations, operation)(*args)
    verifier = getattr(operations, "verify_" + operation)
    assert verifier(claim)

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(operations, operation, fail)
    with pytest.raises(type(error), match="backend"):
        verifier(claim)


@pytest.mark.parametrize(
    "operation",
    [
        "representation_profile",
        "additive_energy",
        "sumset_cardinality",
        "direct_sum_predicate",
    ],
)
def test_verifier_preserves_cartesian_resource_refusal(operation: str) -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError

    source = FiniteIntegerSet(elements=(0, 1))
    args = (
        (3, source, source) if operation == "direct_sum_predicate" else (source, source)
    )
    claim = getattr(operations, operation)(*args)
    claim = claim.model_copy(
        update={
            "left": FiniteIntegerSet(elements=tuple(range(257))),
            "right": FiniteIntegerSet(elements=tuple(range(256))),
        }
    )
    with pytest.raises(OperationResourceAdmissionError):
        getattr(operations, "verify_" + operation)(claim)


def test_ordered_difference_verifier_preserves_incomplete_admission() -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError
    from jacobian.math.combinatorics.additive._models import (
        IntegerVector,
        IntegerVectorSet,
    )

    source = IntegerVectorSet(
        vectors=(IntegerVector(coordinates=(0,)), IntegerVector(coordinates=(1,)))
    )
    claim = operations.ordered_difference_profile(source)
    assert operations.verify_ordered_difference_profile(claim)
    large = IntegerVectorSet(
        vectors=tuple(IntegerVector(coordinates=(i,) * 64) for i in range(128))
    )
    claim = claim.model_copy(update={"vectors": large})
    with pytest.raises(OperationResourceAdmissionError):
        operations.verify_ordered_difference_profile(claim)


@pytest.mark.parametrize("alias", [bool, float])
def test_verifiers_distinguish_equal_valued_native_scalar_types(alias: type) -> None:
    source = FiniteIntegerSet(elements=(0,))
    profile = operations.representation_profile(source, source)
    energy = operations.additive_energy(source, source)
    cardinality = operations.sumset_cardinality(source, source)
    tiling = operations.direct_sum_predicate(2, source, source)
    for field in ("sum", "multiplicity"):
        row = profile.entries[0]
        forged = row.model_copy(update={field: alias(getattr(row, field))})
        assert not operations.verify_representation_profile(
            profile.model_copy(update={"entries": (forged,)})
        )
        assert not operations.verify_additive_energy(
            energy.model_copy(update={"decomposition": (forged,)})
        )
    assert not operations.verify_additive_energy(
        energy.model_copy(update={"energy": alias(1)})
    )
    assert not operations.verify_sumset_cardinality(
        cardinality.model_copy(update={"cardinality": alias(1)})
    )
    forged_source = source.model_copy(update={"elements": (alias(0),)})
    assert not operations.verify_sumset_cardinality(
        cardinality.model_copy(update={"support": forged_source})
    )
    assert not operations.verify_representation_profile(
        profile.model_copy(update={"left": forged_source})
    )
    for field, value in (
        ("holds", int(tiling.holds)),
        ("representatives", (alias(0),)),
        ("missing", (alias(1),)),
    ):
        assert not operations.verify_direct_sum_predicate(
            tiling.model_copy(update={field: value})
        )


def test_scalar_verifiers_reject_incomplete_values_and_noncanonical_claim_types() -> (
    None
):
    from jacobian.math.combinatorics.additive._models import DirectSumPredicateResult

    class Subclass(DirectSumPredicateResult):
        pass

    source = FiniteIntegerSet(elements=(0,))
    tiling = operations.direct_sum_predicate(2, source, source)
    assert not operations.verify_direct_sum_predicate(
        Subclass.model_validate(tiling.model_dump())
    )
    support = operations.sumset_cardinality(source, source)
    assert not operations.verify_sumset_cardinality(
        support.model_copy(update={"support": FiniteIntegerSet.model_construct()})
    )


@pytest.mark.parametrize("sign", (-1, 1))
def test_attained_extreme_sum_must_fit_the_scalar_carrier(sign: int) -> None:
    from jacobian.canonical import CanonicalLimits
    from jacobian.catalog.models import OperationResourceAdmissionError

    limit = 10 ** CanonicalLimits().max_integer_digits
    left = FiniteIntegerSet(elements=(sign * (limit - 1),))
    unit = FiniteIntegerSet(elements=(sign,))
    for compute in (
        operations.sumset_cardinality,
        operations.representation_profile,
        operations.additive_energy,
    ):
        with pytest.raises(OperationResourceAdmissionError) as exc:
            compute(left, unit)
        assert (
            exc.value.errors()[0]["type"]
            == "additive_combinatorics.sumset_support_not_composable"
        )
    assert operations.direct_sum_predicate(2, left, unit).representatives == (0,)
    assert operations.representation_profile(
        left, FiniteIntegerSet(elements=(-sign,))
    ).entries[0].sum == sign * (limit - 2)
