"""The authoritative native surface must reach every published operation."""

from __future__ import annotations

import jacobian.math.koszul as koszul
from jacobian.math.koszul._tools import TOOLS

DIRECT_RUNS = (
    "koszul_homology_map",
    "module_koszul_map",
    "module_koszul_sequence_linear_change",
    "module_koszul_top_homology",
)


def test_the_published_domain_functions_are_reachable_from_the_package() -> None:
    # The adapter parity cases call each function through this namespace.
    assert set(DIRECT_RUNS) <= set(koszul.__all__)


def test_every_published_result_carrier_is_reachable_from_the_package() -> None:
    for result_type in {tool.result_type for tool in TOOLS}:
        assert getattr(koszul, result_type.__name__) is result_type


def test_wire_request_models_stay_out_of_the_native_surface() -> None:
    """The native API takes domain values, not wire envelopes."""
    assert not [name for name in koszul.__all__ if name.endswith("Request")]
