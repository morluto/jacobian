"""Migrated operations retain one published identifier."""

from jacobian.catalog.builtins import BUILTIN_TOOLS


def test_retired_number_theory_identifiers_stay_out_of_discovery() -> None:
    published = {tool.operation_id for tool in BUILTIN_TOOLS}
    for current, retired in (
        (
            "class_function.inner_product.compute",
            "number_theory.character.inner_product.compute",
        ),
        (
            "integer.divisibility_poset.compute",
            "number_theory.divisibility_poset.compute",
        ),
        (
            "function_field.element.multiply.compute",
            "number_theory.function_field.multiply.compute",
        ),
    ):
        assert current in published
        assert retired not in published
