from __future__ import annotations

from typing import cast

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.posets.core._closure_models import LowerClosureRequest
from jacobian.math.combinatorics.posets.core._closure_tools import lower_closure
from jacobian.math.combinatorics.posets.core._models import (
    ElementRank,
    FinitePoset,
    FinitePosetRequest,
    IncomparablePair,
    LinearExtensionRequest,
    MobiusFunctionRequest,
    OrderedPair,
    finite_poset_digest,
)
from jacobian.math.combinatorics.posets.core.operations import (
    linear_extension_count,
    materialize_finite_poset,
    maximal_chains,
    verify_finite_poset,
    width,
)


def _materialize(elements: list[str], relation: list[tuple[str, str]]) -> FinitePoset:
    request = FinitePosetRequest.model_validate(
        {
            "elements": elements,
            "relation": [{"lower": lower, "upper": upper} for lower, upper in relation],
            "interpretation": "COVER_EDGES",
        }
    )
    return materialize_finite_poset(
        request.elements,
        request.relation,
        request.interpretation,
        request.reflexive_pairs,
    )


def _materialize_request(request: FinitePosetRequest) -> FinitePoset:
    return materialize_finite_poset(
        request.elements,
        request.relation,
        request.interpretation,
        request.reflexive_pairs,
    )


def _assert_code(exc: pytest.ExceptionInfo[ValidationError], code: str) -> None:
    assert exc.value.errors()[0]["type"] == code


def _assert_operation_code(
    exc: pytest.ExceptionInfo[OperationDomainValidationError], code: str
) -> None:
    assert exc.value.errors()[0]["type"] == code


def test_width_returns_a_matching_chain_cover_and_antichain() -> None:
    poset = _materialize(["a", "b", "c", "d"], [("a", "b"), ("c", "d")])

    result = width(poset)

    assert result.width == 2
    assert result.maximum_antichain == ("b", "d")
    assert {
        element for chain in result.minimum_chain_cover for element in chain.elements
    } == {
        "a",
        "b",
        "c",
        "d",
    }
    assert len(result.minimum_chain_cover) == result.width


def test_cover_relation_rejects_cycles_and_redundant_edges() -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        _materialize_request(
            FinitePosetRequest.model_validate(
                {
                    "elements": ["a", "b"],
                    "relation": [
                        {"lower": "a", "upper": "b"},
                        {"lower": "b", "upper": "a"},
                    ],
                    "interpretation": "COVER_EDGES",
                }
            )
        )
    _assert_operation_code(exc, "poset.relation_antisymmetric")
    with pytest.raises(OperationDomainValidationError) as exc:
        _materialize_request(
            FinitePosetRequest.model_validate(
                {
                    "elements": ["a", "b", "c"],
                    "relation": [
                        {"lower": "a", "upper": "b"},
                        {"lower": "b", "upper": "c"},
                        {"lower": "a", "upper": "c"},
                    ],
                    "interpretation": "COVER_EDGES",
                }
            )
        )
    _assert_operation_code(exc, "poset.cover_edges_transitive_redundancy")


def test_serialized_poset_keeps_order_profile_as_a_claim() -> None:
    poset = FinitePoset.model_validate(
        {
            "elements": ["a", "b"],
            "strict_order_pairs": [
                {"lower": "a", "upper": "b"},
                {"lower": "b", "upper": "a"},
            ],
            "cover_relations": [],
            "incomparable_pairs": [],
            "minimal_elements": [],
            "maximal_elements": [],
            "graded": False,
            "ranks": None,
            "poset_digest": "sha256:" + "0" * 64,
        }
    )
    assert verify_finite_poset(poset) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(poset)
    assert exc_info.value.errors()[0]["type"] == "poset.relation_antisymmetric"
    with pytest.raises(OperationDomainValidationError) as exc_info:
        lower_closure(LowerClosureRequest.model_construct(poset=poset, subset=("a",)))
    assert exc_info.value.errors()[0]["type"] == "poset.relation_antisymmetric"


def test_consumers_reject_forged_noncanonical_carrier_order() -> None:
    poset = _materialize(["a", "b"], [("a", "b")])
    assert verify_finite_poset(poset) is True
    strict_order_pairs = (OrderedPair(lower="a", upper="b"),)
    cover_relations = (OrderedPair(lower="a", upper="b"),)
    ranks = (ElementRank(element="b", rank=1), ElementRank(element="a", rank=0))
    forged = FinitePoset.model_construct(
        elements=("b", "a"),
        strict_order_pairs=strict_order_pairs,
        cover_relations=cover_relations,
        incomparable_pairs=(),
        minimal_elements=("a",),
        maximal_elements=("b",),
        graded=True,
        ranks=ranks,
        poset_digest=finite_poset_digest(
            elements=("b", "a"),
            strict_order_pairs=strict_order_pairs,
            cover_relations=cover_relations,
            incomparable_pairs=(),
            minimal_elements=("a",),
            maximal_elements=("b",),
            graded=True,
            ranks=ranks,
        ),
    )

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        lower_closure(LowerClosureRequest.model_construct(poset=forged, subset=("b",)))
    # Canonical carrier order must be sorted.
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_model_bypassed_nested_claims_as_domain_errors() -> None:
    poset = _materialize(["a", "b"], [])
    malformed_claims = (
        poset.model_copy(update={"incomparable_pairs": (object(),)}),
        poset.model_copy(update={"strict_order_pairs": (object(),)}),
        poset.model_copy(
            update={
                "strict_order_pairs": (
                    OrderedPair.model_construct(lower=object(), upper="b"),
                )
            }
        ),
    )

    for malformed in malformed_claims:
        assert verify_finite_poset(malformed) is False
        with pytest.raises(OperationDomainValidationError) as exc_info:
            width(malformed)
        assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_mixed_carrier_elements_as_domain_errors() -> None:
    poset = _materialize(["a"], [])
    malformed = poset.model_copy(update={"elements": ("a", object())})

    assert verify_finite_poset(malformed) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(malformed)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_str_subclass_carrier_labels_as_domain_errors() -> None:
    class CarrierSubclass(str):
        pass

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_elements = tuple(CarrierSubclass(element) for element in poset.elements)
    assert forged_elements == poset.elements
    assert any(type(element) is not str for element in forged_elements)
    forged = poset.model_copy(
        update={
            "elements": forged_elements,
            "poset_digest": finite_poset_digest(
                elements=forged_elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_str_subclass_pair_labels_as_domain_errors() -> None:
    class LabelSubclass(str):
        pass

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_order = tuple(
        OrderedPair.model_construct(
            lower=LabelSubclass(pair.lower), upper=LabelSubclass(pair.upper)
        )
        for pair in poset.strict_order_pairs
    )
    forged = poset.model_copy(
        update={
            "strict_order_pairs": forged_order,
            "cover_relations": forged_order,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=forged_order,
                cover_relations=forged_order,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"

    antichain = _materialize(["a", "b"], [])
    forged_incomparable = tuple(
        IncomparablePair.model_construct(
            left=LabelSubclass(pair.left), right=LabelSubclass(pair.right)
        )
        for pair in antichain.incomparable_pairs
    )
    forged_antichain = antichain.model_copy(
        update={
            "incomparable_pairs": forged_incomparable,
            "poset_digest": finite_poset_digest(
                elements=antichain.elements,
                strict_order_pairs=antichain.strict_order_pairs,
                cover_relations=antichain.cover_relations,
                incomparable_pairs=forged_incomparable,
                minimal_elements=antichain.minimal_elements,
                maximal_elements=antichain.maximal_elements,
                graded=antichain.graded,
                ranks=antichain.ranks,
            ),
        }
    )
    assert verify_finite_poset(forged_antichain) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged_antichain)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"

    forged_ranks = tuple(
        ElementRank.model_construct(
            element=LabelSubclass(entry.element), rank=entry.rank
        )
        for entry in poset.ranks or ()
    )
    forged_ranked = poset.model_copy(
        update={
            "ranks": forged_ranks,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=forged_ranks,
            ),
        }
    )
    assert verify_finite_poset(forged_ranked) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged_ranked)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_integer_graded_flag_as_domain_errors() -> None:
    poset = _materialize(["a", "b"], [("a", "b")])
    forged = poset.model_copy(
        update={
            "graded": 1,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=1,  # type: ignore[arg-type]
                ranks=poset.ranks,
            ),
        }
    )

    assert type(forged.graded) is int
    assert forged.graded == 1
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_foreign_ordered_pair_models_as_domain_errors() -> None:
    class ForeignOrderedPair(OrderedPair):
        extra: str = "foreign"

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_pairs = tuple(
        ForeignOrderedPair(lower=pair.lower, upper=pair.upper)
        for pair in poset.strict_order_pairs
    )
    forged = poset.model_copy(
        update={
            "strict_order_pairs": forged_pairs,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=forged_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )

    assert all(isinstance(pair, OrderedPair) for pair in forged.strict_order_pairs)
    assert any(type(pair) is not OrderedPair for pair in forged.strict_order_pairs)
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_foreign_rank_models_as_domain_errors() -> None:
    class ForeignRank(ElementRank):
        extra: str = "foreign"

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_ranks = tuple(
        ForeignRank(element=entry.element, rank=entry.rank)
        for entry in poset.ranks or ()
    )
    forged = poset.model_copy(
        update={
            "ranks": forged_ranks,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=forged_ranks,
            ),
        }
    )

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_foreign_incomparable_pair_models_as_domain_errors() -> None:
    class ForeignPair(IncomparablePair):
        extra: str = "foreign"

    poset = _materialize(["a", "b"], [])
    forged_pairs = tuple(
        ForeignPair(left=pair.left, right=pair.right)
        for pair in poset.incomparable_pairs
    )
    forged = poset.model_copy(
        update={
            "incomparable_pairs": forged_pairs,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=forged_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_list_incomparable_pair_containers_as_domain_errors() -> None:
    poset = _materialize(["a", "b"], [])
    forged = poset.model_copy(
        update={"incomparable_pairs": list(poset.incomparable_pairs)}
    )

    assert type(cast(object, forged.incomparable_pairs)) is list
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_duck_typed_ordered_pair_carriers_as_domain_errors() -> None:
    class ForeignOrder:
        def __init__(self, lower: str, upper: str) -> None:
            self.lower = lower
            self.upper = upper

        def model_dump(self, mode: str = "json") -> dict[str, str]:
            return {"lower": self.lower, "upper": self.upper, "extra": "foreign"}

        def __eq__(self, other: object) -> bool:
            return (
                getattr(other, "lower", None) == self.lower
                and getattr(other, "upper", None) == self.upper
            )

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_pairs = tuple(
        ForeignOrder(pair.lower, pair.upper) for pair in poset.strict_order_pairs
    )
    forged = poset.model_copy(
        update={
            "strict_order_pairs": forged_pairs,
            "cover_relations": forged_pairs,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=forged_pairs,  # type: ignore[arg-type]
                cover_relations=forged_pairs,  # type: ignore[arg-type]
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=poset.minimal_elements,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_equality_forging_digest_subclasses_as_domain_errors() -> None:
    class AlwaysEqualDigest(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return hash(str(self))

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_digest = AlwaysEqualDigest("sha256:" + "0" * 64)
    forged = poset.model_copy(update={"poset_digest": forged_digest})

    assert type(forged.poset_digest) is not str
    assert forged.poset_digest == poset.poset_digest
    assert poset.poset_digest != "sha256:" + "0" * 64
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_consumers_reject_equality_forging_extremal_label_subclasses() -> None:
    class ForeignMinimum(str):
        def __eq__(self, other: object) -> bool:
            return other == "a"

        def __hash__(self) -> int:
            return hash("a")

    poset = _materialize(["a", "b"], [("a", "b")])
    forged_minimal = (ForeignMinimum("x"),)
    assert forged_minimal == poset.minimal_elements
    assert "x" not in poset.elements
    forged = poset.model_copy(
        update={
            "minimal_elements": forged_minimal,
            "poset_digest": finite_poset_digest(
                elements=poset.elements,
                strict_order_pairs=poset.strict_order_pairs,
                cover_relations=poset.cover_relations,
                incomparable_pairs=poset.incomparable_pairs,
                minimal_elements=forged_minimal,
                maximal_elements=poset.maximal_elements,
                graded=poset.graded,
                ranks=poset.ranks,
            ),
        }
    )

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"
    with pytest.raises(OperationDomainValidationError) as exc_info:
        maximal_chains(forged)
    # Noncanonical order/Hasse claims are rejected before enumeration.
    assert exc_info.value.errors()[0]["type"] == "poset.maximal_chains.source_claims"


def test_consumers_reject_finite_poset_subclasses_as_domain_errors() -> None:
    class ForeignPoset(FinitePoset):
        extra: str = "foreign"

    poset = _materialize(["a", "b"], [("a", "b")])
    forged = ForeignPoset(**poset.model_dump(mode="python"), extra="foreign")

    assert isinstance(forged, FinitePoset)
    assert type(forged) is not FinitePoset
    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"
    with pytest.raises(OperationDomainValidationError) as exc_info:
        maximal_chains(forged)
    # Subclassed posets are not the canonical typed value.
    assert exc_info.value.errors()[0]["type"] == "poset.maximal_chains.request_type"


def test_consumers_reject_boolean_rank_claims_as_domain_errors() -> None:
    poset = _materialize(["a", "b"], [("a", "b")])
    forged_ranks = tuple(
        ElementRank.model_construct(element=entry.element, rank=False)
        if entry.rank == 0
        else entry
        for entry in poset.ranks or ()
    )
    forged = poset.model_copy(update={"ranks": forged_ranks})

    assert verify_finite_poset(forged) is False
    with pytest.raises(OperationDomainValidationError) as exc_info:
        width(forged)
    assert exc_info.value.errors()[0]["type"] == "poset.invalid_canonical_value"


def test_comparable_pairs_require_complete_transitive_relation() -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        _materialize_request(
            FinitePosetRequest.model_validate(
                {
                    "elements": ["a", "b", "c"],
                    "relation": [
                        {"lower": "a", "upper": "b"},
                        {"lower": "b", "upper": "c"},
                    ],
                    "interpretation": "COMPARABLE_PAIRS",
                }
            )
        )
    _assert_operation_code(exc, "poset.comparable_pairs_complete")


def test_required_reflexive_policy_binds_the_entire_diagonal() -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        _materialize_request(
            FinitePosetRequest.model_validate(
                {
                    "elements": ["a", "b"],
                    "relation": [{"lower": "a", "upper": "a"}],
                    "interpretation": "COMPARABLE_PAIRS",
                    "reflexive_pairs": "REQUIRED",
                }
            )
        )
    _assert_operation_code(exc, "poset.required_reflexive_full_carrier")


def test_linear_extension_contract_has_a_separate_exponential_bound() -> None:
    antichain = _materialize([f"x{index}" for index in range(21)], [])
    request = LinearExtensionRequest(poset=antichain)
    with pytest.raises(OperationDomainValidationError) as exc:
        linear_extension_count(request.poset)
    _assert_operation_code(exc, "poset.linear_extension_size_bound")


def test_selected_mobius_scope_rejects_nonintervals_and_empty_selection() -> None:
    poset = _materialize(["a", "b"], [])
    with pytest.raises(ValidationError) as exc:
        MobiusFunctionRequest.model_validate(
            {"poset": poset, "scope": "SELECTED_INTERVALS"}
        )
    _assert_code(exc, "poset.selected_scope_nonempty")
    with pytest.raises(ValidationError) as exc:
        MobiusFunctionRequest.model_validate(
            {
                "poset": poset,
                "scope": "SELECTED_INTERVALS",
                "intervals": [{"lower": "a", "upper": "b"}],
            }
        )
    _assert_code(exc, "poset.interval_is_comparable")


def test_native_restrictions_and_incidence_functions_stay_on_the_named_carrier() -> (
    None
):
    from jacobian.math.combinatorics.posets.core import operations as native
    from jacobian.math.combinatorics.posets.core._models import MobiusValue

    chain = _materialize(["a", "b"], [("a", "b")])
    foreign = "foreign"
    for restrict in (
        native.induced_subposet,
        native.lower_closure,
        native.upper_closure,
    ):
        for invalid in ((), (foreign,), (*chain.elements, foreign)):
            with pytest.raises(OperationDomainValidationError):
                restrict(chain, invalid)
    x, y = chain.elements[:2]
    row = MobiusValue(lower=x, upper=y, value=1)
    for invalid_rows in (
        (row, row),
        (MobiusValue(lower=y, upper=x, value=1),),
        (MobiusValue(lower=foreign, upper=x, value=1),),
    ):
        with pytest.raises(OperationDomainValidationError):
            native.zeta_transform(chain, invalid_rows)
        for first, second in (((), invalid_rows), (invalid_rows, ())):
            with pytest.raises(OperationDomainValidationError):
                native.incidence_convolution(chain, first, second)


def test_native_presentation_enforces_carrier_limit_before_closure() -> None:
    request = FinitePosetRequest.model_validate({"interpretation": "COVER_EDGES"})
    elements = tuple(f"v{i:02}" for i in range(65))
    with pytest.raises(OperationDomainValidationError):
        materialize_finite_poset(
            elements, (), request.interpretation, request.reflexive_pairs
        )
    assert verify_finite_poset(
        materialize_finite_poset(
            elements[:-1], (), request.interpretation, request.reflexive_pairs
        )
    )


def test_malformed_native_containers_raise_domain_errors() -> None:
    from typing import Any

    from jacobian.math.combinatorics.posets.core import operations as native
    from jacobian.math.combinatorics.posets.core._models import (
        MobiusScope,
        MobiusValue,
        PosetInterval,
        PosetSubset,
    )

    poset = _materialize(["a"], [])
    malformed: tuple[Any, ...] = (None, "a", 1, {})
    for value in malformed:
        with pytest.raises(OperationDomainValidationError):
            native.lower_closure(poset, value)
        with pytest.raises(OperationDomainValidationError):
            native.closure(poset, value, "LOWER")
        with pytest.raises(OperationDomainValidationError):
            native.zeta_transform(poset, value)
        with pytest.raises(OperationDomainValidationError):
            native.mobius_function(poset, MobiusScope.SELECTED_INTERVALS, value)
    with pytest.raises(OperationDomainValidationError):
        native.zeta_transform(poset, (MobiusValue.model_construct(),))
    with pytest.raises(OperationDomainValidationError):
        native.mobius_function(
            poset, MobiusScope.SELECTED_INTERVALS, (PosetInterval.model_construct(),)
        )
    with pytest.raises(OperationDomainValidationError):
        native.closure(poset, PosetSubset.model_construct(elements=None), "LOWER")
