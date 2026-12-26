"""Required public API for jacobian.math.combinatorics.posets.formal_concepts."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.combinatorics.posets import (
    formal_concepts as formal_concept_analysis,
)


def test_required_public_api_symbols() -> None:
    expected = (
        "AttributeImplication",
        "CanonicalImplicationBasisResult",
        "DGBasisClosureRow",
        "DGBasisWork",
        "FiniteAttributeImplicationSystem",
        "FormalAttributeSubset",
        "FormalConcept",
        "FormalContext",
        "FormalObjectSubset",
        "ImplicationClosureResult",
        "ImplicationClosureWork",
        "ImplicationDerivation",
        "PseudoIntent",
        "attribute_closure",
        "attribute_derivation",
        "concept_from_attributes",
        "concept_from_objects",
        "concept_lattice",
        "duquenne_guigues_basis",
        "enumerate_concepts",
        "implication_closure",
        "object_closure",
        "object_derivation",
        "verify_closure",
        "verify_concept",
        "verify_concept_lattice",
        "verify_derivation",
        "verify_enumerate_concepts",
    )
    assert_public_exports(formal_concept_analysis, expected)
