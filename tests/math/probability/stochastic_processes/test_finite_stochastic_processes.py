"""Tests for finite stochastic process operations."""

from __future__ import annotations

import json
from typing import cast

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.probability.stochastic_processes import (
    FiniteProbabilitySpace,
    FiniteRandomVariable,
    FiniteSigmaAlgebra,
)
from jacobian.math.probability.stochastic_processes._admission import (
    admit_probability_space,
)
from jacobian.math.probability.stochastic_processes._models import (
    MAX_PROCESS_TIME_STEPS,
    ConditionalExpectationRequest,
    DoobMartingaleRequest,
    DoobMartingaleResult,
    FiltrationRequest,
    FiltrationResult,
    FromObservationRequest,
)
from jacobian.math.probability.stochastic_processes._tools import (
    TOOLS,
    compute_conditional_expectation,
    compute_doob_martingale,
    compute_filtration,
    compute_sigma_from_observation,
)
from jacobian.math.probability.stochastic_processes.operations import (
    conditional_expectation,
    filtration_natural,
    sigma_algebra_from_observation,
    sigma_algebra_join,
    verify_doob_martingale,
    verify_filtration,
)


def _coin_space() -> FiniteProbabilitySpace:
    return FiniteProbabilitySpace(
        samples=("H", "T"),
        masses=(_q(1, 2), _q(1, 2)),
    )


def _q(numerator: int, denominator: int = 1) -> CanonicalRational:
    return CanonicalRational.from_integer_ratio(numerator, denominator)


def test_catalog_contains_only_audited_agent_outcomes() -> None:
    expected_ids = {
        "probability.finite_sigma_algebra.from_observation.compute",
        "probability.finite_sigma_algebra.join.compute",
        "probability.conditional_expectation.finite.compute",
        "probability.filtration.natural.compute",
        "probability.process.doob_martingale.compute",
    }
    assert {
        t.operation_id
        for t in TOOLS
        if t.operation_id.startswith("probability.finite_sigma_algebra.")
        or t.operation_id.startswith("probability.conditional_expectation.")
        or t.operation_id.startswith("probability.filtration.")
        or t.operation_id.startswith("probability.process.doob_martingale.")
    } == expected_ids


class TestSigmaFromObservation:
    def test_coin_observation(self) -> None:
        result = compute_sigma_from_observation(
            FromObservationRequest(space=_coin_space(), observation=("heads", "tails"))
        )
        assert result.blocks == (("H",), ("T",))

    def test_constant_observation(self) -> None:
        result = compute_sigma_from_observation(
            FromObservationRequest(space=_coin_space(), observation=("same", "same"))
        )
        assert result.blocks == (("H", "T"),)


class TestJoin:
    def test_trivial_join(self) -> None:
        sigma = FiniteSigmaAlgebra(space=_coin_space(), blocks=(("H", "T"),))

        result = sigma_algebra_join(sigma, sigma)
        assert result.blocks == (("H", "T"),)


class TestConditionalExpectation:
    @pytest.mark.parametrize(
        ("blocks", "expected"),
        [
            ((("H", "T"),), (_q(1, 2), _q(1, 2))),
            ((("H",), ("T",)), (_q(1), _q(0))),
        ],
    )
    def test_coin(
        self,
        blocks: tuple[tuple[str, ...], ...],
        expected: tuple[CanonicalRational, ...],
    ) -> None:
        rv = FiniteRandomVariable(space=_coin_space(), values=(_q(1), _q(0)))
        sigma = FiniteSigmaAlgebra(space=rv.space, blocks=blocks)
        result = compute_conditional_expectation(
            ConditionalExpectationRequest(rv=rv, sigma=sigma)
        )
        assert result.values == expected

    def test_exact_result_may_grow_beyond_input_digit_bound(self) -> None:
        left = 10**255 + 19
        right = 10**255 + 21
        rv = FiniteRandomVariable(
            space=_coin_space(), values=(_q(1, left), _q(1, right))
        )
        sigma = FiniteSigmaAlgebra(space=_coin_space(), blocks=(("H", "T"),))

        result = compute_conditional_expectation(
            ConditionalExpectationRequest(rv=rv, sigma=sigma)
        )

        assert result.values == (_q(left + right, 2 * left * right),) * 2
        assert len(str(result.values[0].den)) > 256


class TestFiltration:
    def test_single_step(self) -> None:
        result = compute_filtration(
            FiltrationRequest(
                space=_coin_space(),
                observations=(("heads", "tails"),),
            )
        )
        assert len(result.sigmas) == 1
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert verify_filtration(decoded)
        assert not verify_filtration(decoded.model_copy(update={"sigmas": ()}))
        assert not verify_filtration(cast(FiltrationResult, object()))
        assert not verify_filtration(decoded.model_copy(update={"space": object()}))

    def test_time_axis_is_bounded_for_requests_and_native_calls(self) -> None:
        observations = (("heads", "tails"),) * (MAX_PROCESS_TIME_STEPS + 1)
        with pytest.raises(ValidationError):
            FiltrationRequest(space=_coin_space(), observations=observations)
        with pytest.raises(OperationDomainValidationError) as error:
            filtration_natural(_coin_space(), observations)
        assert error.value.errors()[0]["type"].endswith("time_axis_bound")


class TestDoobMartingale:
    def test_coin_doob(self) -> None:
        result = compute_doob_martingale(
            DoobMartingaleRequest(
                space=_coin_space(),
                observations=(("heads", "tails"),),
                payoff=(_q(1), _q(0)),
            )
        )
        assert len(result.martingale) == 1
        assert result.martingale[0].values == (_q(1), _q(0))
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert verify_doob_martingale(decoded)
        (row,) = decoded.martingale
        other = FiniteProbabilitySpace(samples=("H",), masses=(_q(1),))
        for rows in [
            None,
            (object(),),
            (row.model_copy(update={"values": (_q(0), _q(0))}),),
            (row.model_copy(update={"space": other}),),
        ]:
            assert not verify_doob_martingale(
                decoded.model_copy(update={"martingale": rows})
            )
        forged = (decoded.payoff[0].model_copy(update={"den": "0"}), decoded.payoff[1])
        assert not verify_doob_martingale(decoded.model_copy(update={"payoff": forged}))
        assert not verify_doob_martingale(cast(DoobMartingaleResult, object()))

    def test_weighted_means_follow_sample_order_and_observation_history(self) -> None:
        space = FiniteProbabilitySpace(
            samples=("d", "a", "c", "b"), masses=tuple(_q(i, 10) for i in range(1, 5))
        )
        payoff = tuple(_q(i) for i in (0, 3, 6, 9))
        observations = (("x",) * 4, ("a", "b", "a", "b"), ("c", "c", "d", "d"))
        sigmas = filtration_natural(space, observations)
        assert sigmas[-1].blocks == (("d",), ("c",), ("a",), ("b",))
        assert (
            sigma_algebra_join(
                sigmas[1], sigma_algebra_from_observation(space, observations[2])
            )
            == sigmas[-1]
        )
        result = compute_doob_martingale(
            DoobMartingaleRequest(space=space, observations=observations, payoff=payoff)
        )
        assert tuple(row.values for row in result.martingale) == (
            (_q(6),) * 4,
            (_q(9, 2), _q(7)) * 2,
            payoff,
        )

    def test_empty_observation_history_round_trips(self) -> None:
        result = compute_doob_martingale(
            DoobMartingaleRequest(
                space=_coin_space(), observations=(), payoff=(_q(1), _q(0))
            )
        )
        assert result.martingale == ()
        assert verify_doob_martingale(
            type(result).model_validate_json(result.model_dump_json())
        )


class TestValidation:
    def test_probability_axioms_are_not_decoding_claims(self) -> None:
        # Structural transport accepts the source axis and rational vector;
        # positivity and normalization belong to operation admission.
        payload = {
            "samples": ["a", "b"],
            "masses": [{"num": "-1", "den": "3"}, {"num": "1", "den": "3"}],
        }
        decoded = FiniteProbabilitySpace.model_validate_json(json.dumps(payload))
        assert decoded.samples == ("a", "b")
        with pytest.raises(OperationDomainValidationError) as error:
            admit_probability_space(decoded)
        assert error.value.errors()[0]["type"] == (
            "finite_stochastic_process.mass_nonpositive"
        )

    def test_mass_component_bound_is_operation_admission(self) -> None:
        oversized = FiniteProbabilitySpace.model_validate_json(
            json.dumps(
                {
                    "samples": ["a"],
                    "masses": [{"num": "1" + "0" * 256, "den": "1"}],
                }
            )
        )
        with pytest.raises(OperationDomainValidationError) as error:
            admit_probability_space(oversized)
        assert error.value.errors()[0]["type"] == (
            "finite_stochastic_process.mass_component_digits"
        )

    def test_nonpositive_mass_rejected(self) -> None:
        space = FiniteProbabilitySpace(samples=("a",), masses=(_q(0),))
        with pytest.raises(OperationDomainValidationError) as error:
            sigma_algebra_from_observation(
                FiniteProbabilitySpace.model_validate_json(space.model_dump_json()),
                ("x",),
            )
        assert (
            error.value.errors()[0]["type"]
            == "finite_stochastic_process.mass_nonpositive"
        )

    def test_masses_not_summing_to_one_rejected(self) -> None:
        space = FiniteProbabilitySpace(samples=("a", "b"), masses=(_q(1, 3), _q(1, 3)))
        with pytest.raises(OperationDomainValidationError) as error:
            sigma_algebra_from_observation(
                FiniteProbabilitySpace.model_validate_json(space.model_dump_json()),
                ("x", "y"),
            )
        assert (
            error.value.errors()[0]["type"]
            == "finite_stochastic_process.mass_sum_invalid"
        )

    def test_duplicate_samples_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteProbabilitySpace(samples=("a", "a"), masses=(_q(1, 2), _q(1, 2)))
        assert (
            error.value.errors()[0]["type"]
            == "finite_stochastic_process.sample_duplicate"
        )

    @pytest.mark.parametrize("blocks", [(("H",),), (("H", "T"), ("T",))])
    def test_forged_partition_rejected_by_consumers(
        self, blocks: tuple[tuple[str, ...], ...]
    ) -> None:
        space = _coin_space()
        sigma = FiniteSigmaAlgebra.model_validate_json(
            FiniteSigmaAlgebra(space=space, blocks=blocks).model_dump_json()
        )
        valid = sigma_algebra_from_observation(space, ("x", "y"))
        with pytest.raises(OperationDomainValidationError):
            sigma_algebra_join(sigma, valid)
        with pytest.raises(OperationDomainValidationError):
            conditional_expectation(
                FiniteRandomVariable(space=space, values=(_q(0), _q(1))), sigma
            )

    @pytest.mark.parametrize(
        "payoff",
        ["0/0", "1/0", {"num": "0", "den": "0"}, {"num": "1", "den": "0"}],
    )
    def test_doob_rejects_invalid_payoff_rationals(self, payoff: object) -> None:
        with pytest.raises(ValidationError):
            DoobMartingaleRequest.model_validate(
                {
                    "space": _coin_space().model_dump(mode="json"),
                    "observations": [["heads", "tails"]],
                    "payoff": [payoff, {"num": "0", "den": "1"}],
                }
            )
