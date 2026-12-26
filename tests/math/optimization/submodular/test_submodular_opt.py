"""Tests for submodular optimization operations."""

import json
from itertools import combinations

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.optimization.submodular._models import (
    MonotonicityCheckRequest,
    SetFunction,
    SetFunctionEntry,
    SetFunctionEvalRequest,
    SubmodularityCheckRequest,
)
from jacobian.math.optimization.submodular.operations import (
    check_monotonicity,
    check_submodularity,
    evaluate_set_function,
    verify_monotonicity,
    verify_set_function_evaluation,
    verify_submodularity,
)


def _make_uniform_function(n: int) -> SetFunction:
    """f(S) = |S| for ground set {0, ..., n-1}."""
    entries = []
    for mask in range(1 << n):
        subset = tuple(i for i in range(n) if mask & (1 << i))
        entries.append(_entry(subset, len(subset)))
    return SetFunction(ground_set_size=n, entries=tuple(entries))


def _entry(subset: tuple[int, ...], num: int, den: int = 1) -> SetFunctionEntry:
    return SetFunctionEntry.model_validate(
        {
            "subset": subset,
            "value": {"num": num, "den": den},
        }
    )


class TestSetFunctionEval:
    def test_simple(self) -> None:
        fn = _make_uniform_function(2)
        req = SetFunctionEvalRequest(function=fn, subset=(0, 1))
        result = evaluate_set_function(req.function, req.subset)
        assert result.value == CanonicalRational(num=2, den=1)
        assert result.function == fn
        assert result.subset == (0, 1)
        assert verify_set_function_evaluation(
            type(result).model_validate_json(result.model_dump_json())
        )
        forged = result.model_dump(mode="json")
        forged["value"] = {"num": "3", "den": "1"}
        with pytest.raises(ValidationError, match="source table value"):
            type(result).model_validate_json(json.dumps(forged))

    @pytest.mark.parametrize("subset", ((2,), (0, 0)))
    def test_serialized_result_rejects_subset_outside_source(
        self, subset: tuple[int, ...]
    ) -> None:
        result = evaluate_set_function(_make_uniform_function(1), (0,))
        payload = result.model_dump()
        payload["subset"] = subset
        with pytest.raises(ValidationError):
            type(result).model_validate(payload)

        # Verifiers remain total for callers that forge unchecked model copies.
        assert not verify_set_function_evaluation(
            result.model_copy(update={"subset": subset})
        )

    def test_fractional_value_uses_the_shared_canonical_rational(self) -> None:
        function = SetFunction(
            ground_set_size=0,
            entries=(_entry((), 1, 2),),
        )

        result = evaluate_set_function(function, ())

        assert result.value == CanonicalRational(num=1, den=2)
        assert result.model_dump(mode="json")["value"] == {"num": "1", "den": "2"}

    def test_rejects_duplicate_eval_subset(self) -> None:
        with pytest.raises(ValidationError) as error:
            SetFunctionEvalRequest(function=_make_uniform_function(1), subset=(0, 0))
        assert (
            error.value.errors()[0]["type"]
            == "submodular_opt.subset_elements_not_unique"
        )


class TestSetFunctionDecisions:
    @pytest.mark.parametrize("cap", [1, 2])
    def test_capped_cardinality(self, cap: int) -> None:
        # cap=1 gives strict diminishing returns, cap=2 gives equality.
        fn = SetFunction(
            ground_set_size=2,
            entries=(
                _entry((), 0),
                _entry((0,), 1),
                _entry((1,), 1),
                _entry((0, 1), cap),
            ),
        )
        mono = check_monotonicity(fn)
        sub = check_submodularity(fn)
        assert mono.is_monotone and sub.is_submodular
        assert verify_monotonicity(mono.model_validate_json(mono.model_dump_json()))
        assert verify_submodularity(sub.model_validate_json(sub.model_dump_json()))

    def test_rejects_incomplete_table(self) -> None:
        with pytest.raises(ValidationError) as error:
            SetFunction(
                ground_set_size=2,
                entries=(
                    _entry((), 0),
                    _entry((0, 1), -1),
                ),
            )
        assert (
            error.value.errors()[0]["type"]
            == "submodular_opt.table_entry_count_mismatch"
        )


class TestKernelEquivalence:
    """Cross-check the local characterizations against brute-force oracles."""

    @staticmethod
    def _random_function(n: int, seed: int, fractional: bool = False) -> SetFunction:
        import random
        from fractions import Fraction

        generator = random.Random(seed)
        entries = []
        for mask in range(1 << n):
            subset = tuple(i for i in range(n) if mask & (1 << i))
            if fractional and generator.random() < 0.5:
                fraction = Fraction(generator.randint(-20, 20), generator.randint(1, 7))
            else:
                fraction = Fraction(generator.randint(-50, 50), 1)
            entries.append(
                SetFunctionEntry(
                    subset=subset,
                    value=CanonicalRational.from_fraction(fraction),
                )
            )
        return SetFunction(ground_set_size=n, entries=tuple(entries))

    @pytest.mark.parametrize(
        ("n", "seeds", "fractional"), [(6, range(6), False), (5, range(100, 104), True)]
    )
    def test_local_matches_all_pairs(
        self, n: int, seeds: range, fractional: bool
    ) -> None:
        for seed in seeds:
            function = self._random_function(n, seed, fractional)
            table = {
                frozenset(entry.subset): entry.value.as_fraction()
                for entry in function.entries
            }
            monotone = all(table[a] <= table[b] for a in table for b in table if a < b)
            submodular = all(
                table[a] + table[b] >= table[a | b] + table[a & b]
                for a, b in combinations(table, 2)
            )
            assert check_monotonicity(function).is_monotone == monotone, seed
            assert check_submodularity(function).is_submodular == submodular, seed

    def test_violation_retains_a_structured_witness(self) -> None:
        # f({}) = 0 but f({0}) = -1 violates monotonicity at a covering edge.
        function = SetFunction(
            ground_set_size=1, entries=(_entry((), 0), _entry((0,), -1))
        )
        result = check_monotonicity(function)
        assert result.is_monotone is False
        assert result.function == function
        assert result.violation is not None
        assert result.violation.subset == ()
        assert result.violation.added_element == 0
        assert result.violation.lower_value == CanonicalRational(num=0, den=1)
        assert result.violation.upper_value == CanonicalRational(num=-1, den=1)
        assert verify_monotonicity(result)
        assert not verify_monotonicity(result.model_copy(update={"is_monotone": True}))
        forged = result.model_copy(
            update={
                "violation": result.violation.model_copy(update={"added_element": 1})
            }
        )
        assert not verify_monotonicity(forged)

    def test_complete_table_admission_is_structural(self) -> None:
        n = 16
        value = CanonicalRational(num=10**90 - 1, den=1)
        function = SetFunction(
            ground_set_size=n,
            entries=tuple(
                SetFunctionEntry(subset=subset, value=value)
                for size in range(n + 1)
                for subset in combinations(range(n), size)
            ),
        )
        assert len(function.entries) == 1 << n


def test_value_height_bound_keeps_scan_work_small() -> None:
    """Scan requests reject 129-digit values so the ~8M-inequality scan stays
    on small big-ints; the shared entry type keeps admitting them so the
    single-lookup evaluator can return any exact representable height."""
    wide = CanonicalRational(num=10**129 - 1, den=1)
    function = SetFunction(
        ground_set_size=1,
        entries=(
            SetFunctionEntry(subset=(), value=wide),
            SetFunctionEntry(subset=(0,), value=wide),
        ),
    )
    assert evaluate_set_function(function, (0,)).value == wide
    monotonicity_request = MonotonicityCheckRequest(function=function)
    with pytest.raises(OperationDomainValidationError) as error:
        check_monotonicity(monotonicity_request.function)
    assert (
        error.value.errors()[0]["type"] == "submodular_opt.scan_value_height_exceeded"
    )

    valid_function = _make_uniform_function(1)
    monotonicity_claim = check_monotonicity(valid_function).model_copy(
        update={"function": monotonicity_request.function}
    )
    submodularity_claim = check_submodularity(valid_function).model_copy(
        update={"function": monotonicity_request.function}
    )
    assert not verify_monotonicity(monotonicity_claim)
    assert not verify_submodularity(submodularity_claim)
    submodularity_request = SubmodularityCheckRequest(function=function)
    with pytest.raises(OperationDomainValidationError) as error:
        check_submodularity(submodularity_request.function)
    assert (
        error.value.errors()[0]["type"] == "submodular_opt.scan_value_height_exceeded"
    )

    narrow = SetFunctionEntry(
        subset=(0,), value=CanonicalRational(num=10**128 - 1, den=1)
    )
    # Exactly-128-digit values are admitted and the scan completes normally.
    assert (
        check_monotonicity(
            SetFunction(ground_set_size=1, entries=(_entry((), 0), narrow))
        ).is_monotone
        is True
    )


@pytest.mark.parametrize(
    ("subset", "code"),
    [
        ((2,), "subset_element_out_of_range"),
        ((0, 0), "subset_elements_not_unique"),
    ],
)
def test_native_lookup_rejects_invalid_subset(
    subset: tuple[int, ...], code: str
) -> None:
    with pytest.raises(OperationDomainValidationError) as error:
        evaluate_set_function(_make_uniform_function(1), subset)
    assert error.value.errors()[0]["type"] == f"submodular_opt.{code}"


@pytest.mark.parametrize("scale", (1, 3, 19))
def test_decisions_bind_exact_negative_witnesses(scale: int) -> None:
    function = SetFunction(
        ground_set_size=2,
        entries=(
            _entry((1, 0), 2 * scale, 7),
            _entry((0,), 0),
            _entry((), scale, 7),
            _entry((1,), 0),
        ),
    )
    monotonicity = check_monotonicity(function)
    submodularity = check_submodularity(function)
    assert monotonicity.violation is not None
    assert monotonicity.violation.lower_value.as_fraction() > 0
    assert submodularity.violation is not None
    assert submodularity.violation.left_sum.num == 0
    assert (
        submodularity.violation.right_sum.as_fraction()
        == 3 * function.entries[2].value.as_fraction()
    )
    for result, decision_field, value_field in (
        (monotonicity, "is_monotone", "lower_value"),
        (submodularity, "is_submodular", "right_sum"),
    ):
        result_type = type(result)
        assert result_type.model_validate_json(result.model_dump_json()) == result
        payload = result.model_dump(mode="json")
        for change in ({decision_field: True}, {"violation": None}):
            with pytest.raises(ValidationError, match="exactly when"):
                result_type.model_validate_json(json.dumps(payload | change))
        payload["violation"][value_field] = {"num": "51", "den": "1"}
        with pytest.raises(ValidationError, match="source table"):
            result_type.model_validate_json(json.dumps(payload))
