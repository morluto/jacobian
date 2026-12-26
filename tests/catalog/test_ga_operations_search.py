"""Discover and compose the translation representation and its fixed subspace."""

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationMatchRequest
from jacobian.math.polynomials.derivations._models import (
    PolynomialDerivation,
)
from jacobian.math.polynomials.derivations._stable_kernels import (
    ga_stable_subrepresentation,
)
from jacobian.math.polynomials.derivations._stable_models import (
    PolynomialGaFixedSubspaceRequest,
    PolynomialGaStableSubrepresentationRequest,
)
from jacobian.math.polynomials.derivations.operations import (
    ga_action_from_derivation,
)
from jacobian.math.polynomials.values import (
    RationalPolynomial,
)


def _monomial(variable: str, exponent: int | None) -> RationalPolynomial:
    terms = () if exponent is None else ((1, exponent),)
    return RationalPolynomial.model_validate(
        {
            "variables": [variable],
            "polynomial": {
                "terms": [
                    {"coefficient": {"num": c, "den": 1}, "exponents": [e]}
                    for c, e in terms
                ]
            },
        }
    )


def test_discovered_translation_fixes_only_the_constants() -> None:
    catalog = Catalog.open()
    stable_id = "algebraic_group.ga.stable_subrepresentation.compute"
    fixed_id = "algebraic_group.ga.fixed_subspace.compute"
    for need, operation_id in (
        ("Ga-stable finite polynomial span", stable_id),
        ("Ga fixed polynomials", fixed_id),
    ):
        matches = catalog.match(OperationMatchRequest(need=need))
        assert operation_id in {match.operation_id for match in matches.matches}

    stable = catalog.operation(stable_id)
    fixed = catalog.operation(fixed_id)
    assert stable is not None and fixed is not None
    one, x = _monomial("x", 0), _monomial("x", 1)
    action = ga_action_from_derivation(
        PolynomialDerivation(variables=("x",), images=(one,)),
        ((x, one, _monomial("x", None)),),
    )
    request = PolynomialGaStableSubrepresentationRequest(action=action, basis=(one, x))
    span = stable.run(request)
    assert span == ga_stable_subrepresentation(action, (one, x))
    assert span.basis == (one, x)
    source = PolynomialGaFixedSubspaceRequest(subrepresentation=span)
    restored = PolynomialGaFixedSubspaceRequest.model_validate_json(
        source.model_dump_json()
    )
    assert restored == source
    result = fixed.run(restored)
    assert result.basis == (one,)
    assert [[q.as_fraction() for q in row] for row in result.coordinates] == [[1, 0]]
