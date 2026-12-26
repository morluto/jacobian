"""Required public API for finite incidence structures."""

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.combinatorics.designs import incidence_structures


def test_required_public_api_symbols() -> None:
    expected = (
        "ComputedSteinerTripleSystem",
        "ContainmentProfileResult",
        "IncidenceMomentComparison",
        "IncidenceStructure",
        "IncidenceTradeResult",
        "SteinerTripleSystemNotFound",
        "SteinerTripleSystemOutcome",
        "SteinerTripleSystemResult",
        "SteinerTripleSystemShard",
        "SteinerTripleSystemUnknown",
        "check_incidence_trade",
        "complement",
        "construct_steiner_triple_system",
        "containment_profile",
        "degree_profile",
        "derived_residual",
        "dual",
        "gram",
        "incidence_matrix",
        "intersections",
        "levi_graph",
        "restriction",
    )
    assert_public_exports(incidence_structures, expected)
