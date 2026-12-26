"""Required public API for ``jacobian.math.combinatorics.additive``."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.combinatorics import additive as additive_combinatorics


def test_required_public_api_symbols() -> None:
    """Keep canonical additive-combinatorics values and kernels explicit."""

    expected = (
        "IndexSubset",
        "IndexedIntegerSequence",
        "SubsetSumProfile",
        "SubsetSumProfileEntry",
        "additive_energy",
        "direct_sum_predicate",
        "representation_profile",
        "subset_sum_profile",
        "sumset_cardinality",
        "verify_additive_energy",
        "verify_direct_sum_predicate",
        "verify_ordered_difference_profile",
        "verify_representation_profile",
        "verify_sumset_cardinality",
    )
    assert_public_exports(additive_combinatorics, expected)
