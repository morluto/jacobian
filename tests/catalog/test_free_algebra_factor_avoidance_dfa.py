"""One named avoidance DFA feeds native and dispatched language operations."""

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.logic.languages.regular.operations import dfa_run
from jacobian.math.logic.languages.regular.values import DFA


def test_published_operation_output_is_usable_by_regular_language_consumer() -> None:
    catalog = Catalog.open()
    invocation = invoke_operation(
        "free_algebra.factor_avoidance.dfa.compute",
        {"alphabet": ["x", "y"], "forbidden_factors": [["x", "y"]]},
        catalog,
    )
    carrier = DFA.model_validate(invocation.output)
    assert carrier.alphabet is not None
    assert carrier.alphabet.symbols == ("x", "y")
    assert dfa_run(carrier, (1, 0))[0]
    assert not dfa_run(carrier, (0, 1))[0]

    dfa = invocation.output
    run = invoke_operation(
        "regular_language.run.check",
        {"dfa": dfa, "word": [1, 0]},
        catalog,
    )
    count = invoke_operation(
        "regular_language.count_words.compute",
        {"dfa": dfa, "word_length": 2},
        catalog,
    )
    complement = invoke_operation(
        "regular_language.complement.compute", {"dfa": dfa}, catalog
    )
    assert run.output["accepted"] is True
    assert count.output["dfa"]["alphabet"] == {"symbols": ["x", "y"]}
    assert complement.output["dfa"]["alphabet"] == {"symbols": ["x", "y"]}
    assert count.output["count"] == "3"
    inverse = DFA.model_validate(complement.output["dfa"])
    assert dfa_run(inverse, (0, 1))[0]
    assert not dfa_run(inverse, (1, 0))[0]
