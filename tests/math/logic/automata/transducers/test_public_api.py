"""Required public API for jacobian.math.logic.automata.transducers."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic.automata import transducers as finite_state_transducers


def test_required_public_api_symbols() -> None:
    expected = (
        "RationalEdge",
        "RationalTransducer",
        "SubseqFinalOutput",
        "SubseqTransition",
        "SubsequentialTransducer",
        "coaccessible_states",
        "compose_subsequential",
        "identity_transducer",
        "invert_rational",
        "minimize_subsequential",
        "project_rational_relation",
        "rational_relation_outputs_for_input",
        "reachable_state_witnesses",
        "reachable_states",
        "replay_rational_path",
        "restrict_rational_input",
        "run_subsequential",
        "trim_subsequential",
        "verify_composition",
        "verify_minimization",
        "verify_subsequential_run",
        "word_morphism_to_subsequential",
    )
    assert_public_exports(finite_state_transducers, expected)
