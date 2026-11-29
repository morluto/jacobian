"""Tests for submodular optimization operations."""

import json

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


class TestMonotonicity:
    def test_monotone(self) -> None:
        fn = _make_uniform_function(2)
        result = check_monotonicity(fn)
        assert result.is_monotone is True
        assert verify_monotonicity(result.model_validate_json(result.model_dump_json()))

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


class TestSubmodularity:
    def test_modular_is_submodular(self) -> None:
        """f(S) = |S| is modular (hence submodular)."""
        fn = _make_uniform_function(2)
        result = check_submodularity(fn)
        assert result.is_submodular is True
        assert verify_submodularity(
            result.model_validate_json(result.model_dump_json())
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
                    value=CanonicalRational(
                        num=fraction.numerator, den=fraction.denominator
                    ),
                )
            )
        return SetFunction(ground_set_size=n, entries=tuple(entries))

    @staticmethod
    def _bruteforce_monotone(function: SetFunction) -> bool:
        table = {
            frozenset(entry.subset): entry.value.as_fraction()
            for entry in function.entries
        }
        return all(
            low_value <= high_value
            for lower, low_value in table.items()
            for upper, high_value in table.items()
            if lower <= upper
        )

    @staticmethod
    def _bruteforce_submodular(function: SetFunction) -> bool:
        table = {
            tuple(sorted(entry.subset)): entry.value.as_fraction()
            for entry in function.entries
        }
        keys = list(table)
        for left in range(len(keys)):
            s_set = set(keys[left])
            for right in range(left + 1, len(keys)):
                t_key = keys[right]
                t_set = set(t_key)
                union = tuple(sorted(s_set | t_set))
                inter = tuple(sorted(s_set & t_set))
                if table[keys[left]] + table[t_key] < table[union] + table[inter]:
                    return False
        return True

    def test_local_matches_bruteforce_integer_tables(self) -> None:
        for seed in range(6):
            function = self._random_function(6, seed=seed)
            assert check_monotonicity(
                function
            ).is_monotone == self._bruteforce_monotone(function)
            assert check_submodularity(
                function
            ).is_submodular == self._bruteforce_submodular(function)

    def test_local_matches_bruteforce_fractional_tables(self) -> None:
        for seed in range(4):
            function = self._random_function(5, seed=100 + seed, fractional=True)
            assert check_submodularity(
                function
            ).is_submodular == self._bruteforce_submodular(function)

    def test_violation_retains_a_structured_witness(self) -> None:
        # f({}) = 0 but f({0}) = -1 violates monotonicity at a covering edge.
        entries = [
            _entry((), 0),
            _entry((0,), -1),
        ]
        result = check_monotonicity(
            SetFunction(ground_set_size=1, entries=tuple(entries))
        )
        assert result.is_monotone is False
        assert result.function == SetFunction(ground_set_size=1, entries=tuple(entries))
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
        entries = []
        for mask in range(1 << n):
            subset = tuple(i for i in range(n) if mask & (1 << i))
            entries.append(
                SetFunctionEntry(
                    subset=subset,
                    value=CanonicalRational(num=10**90 - 1, den=1),
                )
            )
        function = SetFunction(ground_set_size=16, entries=tuple(entries))
        assert len(function.entries) == 1 << n


def test_value_height_bound_keeps_scan_work_small() -> None:
    """Scan requests reject 129-digit values so the ~8M-inequality scan stays
    on small big-ints; the shared entry type keeps admitting them so the
    single-lookup evaluator can return any exact representable height."""
    wide_empty = SetFunctionEntry(
        subset=(), value=CanonicalRational(num=10**129 - 1, den=1)
    )
    wide_full = SetFunctionEntry(
        subset=(0,), value=CanonicalRational(num=10**129 - 1, den=1)
    )
    monotonicity_request = MonotonicityCheckRequest(
        function=SetFunction(ground_set_size=1, entries=(wide_empty, wide_full))
    )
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
    submodularity_request = SubmodularityCheckRequest(
        function=SetFunction(ground_set_size=1, entries=(wide_empty, wide_full))
    )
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
