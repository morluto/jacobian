"""Exact rational height admission for hypergraph packing weight sums."""

from fractions import Fraction
from math import lcm

from jacobian._exact import CanonicalRational
from jacobian._execution import request_checkpoint

_MAX_SUM_BITS = 96_000


class _PackingWeightGrowthError(ValueError):
    """A shared denominator or lifted numerator exceeds the admitted height."""


def _packing_sum_denominator(weights: tuple[CanonicalRational, ...]) -> int:
    # Every partial sum is bounded after lifting to this denominator.
    denominator = 1
    for index, weight in enumerate(weights):
        if index % 128 == 0:
            request_checkpoint("during packing weight height admission")
        denominator = lcm(denominator, weight.den)
        if denominator.bit_length() > _MAX_SUM_BITS:
            raise _PackingWeightGrowthError(
                "packing weight common denominator exceeds the exact height envelope"
            )
    numerator_bits = max(
        (
            abs(weight.num).bit_length() + (denominator // weight.den).bit_length()
            for weight in weights
        ),
        default=1,
    )
    if numerator_bits + max(1, len(weights)).bit_length() > _MAX_SUM_BITS:
        raise _PackingWeightGrowthError(
            "packing weight sums exceed the exact height envelope"
        )
    return denominator


def _selected_weight_sum(weights: tuple[CanonicalRational, ...]) -> Fraction:
    denominator = _packing_sum_denominator(weights)
    numerator = sum(weight.num * (denominator // weight.den) for weight in weights)
    return Fraction(numerator, denominator)
