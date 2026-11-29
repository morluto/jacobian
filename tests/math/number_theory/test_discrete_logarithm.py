"""Power orbits in finite multiplicative monoids, including nonunits."""

import pytest
from pydantic import ValidationError

from jacobian.math.number_theory._discrete_logarithm import (
    DISCRETE_LOGARITHM_OPERATION,
    DiscreteLogarithmRequest,
    DiscreteLogarithmResult,
)


def test_least_exponent_or_absence_agrees_with_modular_powers() -> None:
    for modulus in range(2, 21):
        for base in range(modulus):
            powers = [pow(base, exponent, modulus) for exponent in range(modulus)]
            for target in range(modulus):
                result = DISCRETE_LOGARITHM_OPERATION.run(
                    DiscreteLogarithmRequest(base=base, target=target, modulus=modulus)
                )
                expected = powers.index(target) if target in powers else None
                assert result.discrete_log == expected
                assert result.status == (
                    "SOLVED" if expected is not None else "UNSOLVABLE"
                )
                assert (
                    DiscreteLogarithmResult.model_validate_json(
                        result.model_dump_json()
                    )
                    == result
                )


@pytest.mark.parametrize(
    "base,target,exponent", [(2, 4, 0), (2, 4, 6), (7, 1, 0), (2, 8, None)]
)
def test_decoded_outcomes_bind_the_residue_axis_and_bounded_witness(
    base: int, target: int, exponent: int | None
) -> None:
    with pytest.raises(ValidationError) as error:
        DiscreteLogarithmResult(
            base=base,
            target=target,
            modulus=5,
            status="UNSOLVABLE" if exponent is None else "SOLVED",
            discrete_log=exponent,
        )
    assert error.value.errors()[0]["type"] in {
        "number_theory.discrete_logarithm_residue_range",
        "number_theory.discrete_logarithm_invalid_witness",
    }
