"""Required public API for jacobian.math.logic.automata.petri_nets."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic.automata import petri_nets


def test_required_public_api_symbols() -> None:
    expected = (
        "Marking",
        "PetriNet",
        "PetriPlaceSubset",
        "check_pumping_witness",
        "compute_incidence_matrix",
        "concurrent_step",
        "disjoint_union",
        "enabled_transitions",
        "find_minimal_siphons",
        "find_minimal_traps",
        "fire_transition",
        "marking_commutation_profile",
        "marking_conflict_profile",
        "marking_equation",
        "marking_reachability",
        "petri_invariants",
        "petri_net_matrices",
        "place_set_initial_marking_profile",
        "place_set_support",
        "reachability_graph",
        "reachability_terminal_scc_profile",
        "reachable_dead_markings",
        "relabel_petri_net",
        "replay_firing_sequence",
        "reverse_petri_net",
        "siphon_trap_family",
        "state_equation_target",
        "verify_enabled_transitions",
        "verify_fire_transition",
        "verify_incidence_matrix",
        "verify_invariants",
        "verify_reachability_graph",
        "verify_siphon_trap",
    )
    assert_public_exports(petri_nets, expected)
