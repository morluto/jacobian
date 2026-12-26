import time
from fractions import Fraction

import pytest

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.algebra.trigonometric_rational.operations import (
    GaussianLaurentPolynomial,
    TrigonometricRationalSource,
    normalize_trigonometric_rational,
)

ONE = (Fraction(1), Fraction())
MINUS_ONE = (Fraction(-1), Fraction())
IMAGINARY_UNIT = (Fraction(), Fraction(1))
MINUS_IMAGINARY_UNIT = (Fraction(), Fraction(-1))


def _coefficients(
    poly: GaussianLaurentPolynomial,
) -> dict[int, tuple[Fraction, Fraction]]:
    return {term.exponents[0]: term.coefficient.as_fractions() for term in poly.terms}


@pytest.fixture
def no_gcd_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(_payload: object) -> None:
        raise AssertionError("unexpected Laurent GCD worker")

    monkeypatch.setattr(
        "jacobian.math.algebra.trigonometric_rational.operations.cancel_common_factor",
        forbidden,
    )


def test_pythagorean_identity_normalizes_to_one() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "ADD",
                "children": [
                    {
                        "kind": "POWER",
                        "base": {"kind": "SINE", "angle": {"coefficients": [1]}},
                        "exponent": 2,
                    },
                    {
                        "kind": "POWER",
                        "base": {"kind": "COSINE", "angle": {"coefficients": [1]}},
                        "exponent": 2,
                    },
                ],
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert len(result.numerator.terms) == 1
    assert result.numerator.terms[0].exponents == (0,)
    assert (
        result.numerator.terms[0].coefficient == result.denominator.terms[0].coefficient
    )
    assert result.denominator == result.denominator_nonzero


def test_tangent_retains_cosine_nonzero_locus() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "SINE", "angle": {"coefficients": [1]}},
                "denominator": {"kind": "COSINE", "angle": {"coefficients": [1]}},
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert _coefficients(result.numerator) == {
        2: MINUS_IMAGINARY_UNIT,
        0: IMAGINARY_UNIT,
    }
    assert _coefficients(result.denominator) == {2: ONE, 0: ONE}
    assert result.denominator == result.denominator_nonzero


def test_common_laurent_factors_are_cancelled_but_source_locus_is_retained() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "SINE", "angle": {"coefficients": [1]}},
                "denominator": {
                    "kind": "SINE",
                    "angle": {"coefficients": [1]},
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.numerator.terms[0].exponents == (0,)
    assert result.denominator.terms[0].exponents == (0,)
    assert len(result.denominator_nonzero.terms) == 2
    assert result.denominator != result.denominator_nonzero


def test_zero_quotient_retains_denominator_nonzero_locus() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 0, "den": 1}},
                "denominator": {"kind": "SINE", "angle": {"coefficients": [1]}},
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert not result.numerator.terms
    assert len(result.denominator.terms) == 1
    assert len(result.denominator_nonzero.terms) == 2


def test_oversized_gaussian_output_is_rejected_by_admission() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": [],
            "expression": {
                "kind": "LITERAL",
                "value": {"num": 10**4096, "den": 1},
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError):
        normalize_trigonometric_rational(request)


def test_oversized_angle_exponent_is_rejected_before_expansion() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "SINE",
                "angle": {"coefficients": [4_097]},
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError):
        normalize_trigonometric_rational(request)


def test_boundary_angle_is_kept_when_no_polynomial_reduction_is_needed() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "SINE",
                "angle": {"coefficients": [4_096]},
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert {term.exponents for term in result.numerator.terms} == {
        (4_096,),
        (-4_096,),
    }


def test_boundary_frequency_cancellation_keeps_the_source_locus() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {
                    "kind": "SINE",
                    "angle": {"coefficients": [4_096]},
                },
                "denominator": {
                    "kind": "SINE",
                    "angle": {"coefficients": [4_096]},
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.denominator.terms[0].exponents == (0,)
    assert {term.exponents for term in result.denominator_nonzero.terms} == {
        (4_096,),
        (-4_096,),
    }


def test_nested_reciprocal_retains_inner_sine_locus() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "DIVIDE",
                    "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                    "denominator": {"kind": "SINE", "angle": {"coefficients": [1]}},
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.denominator.terms[0].exponents == (0,)
    assert len(result.denominator_nonzero.terms) == 2
    assert result.denominator != result.denominator_nonzero


def test_zero_power_of_reciprocal_keeps_denominator_locus() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "POWER",
                "base": {
                    "kind": "DIVIDE",
                    "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                    "denominator": {"kind": "SINE", "angle": {"coefficients": [1]}},
                },
                "exponent": 0,
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.numerator.terms[0].exponents == (0,)
    assert result.denominator.terms[0].exponents == (0,)
    assert len(result.denominator_nonzero.terms) == 2
    assert result.denominator != result.denominator_nonzero


def _cosine(coefficient: int) -> dict[str, object]:
    return {"kind": "COSINE", "angle": {"coefficients": [coefficient]}}


def _reciprocal_of_reciprocal(inner: dict[str, object]) -> dict[str, object]:
    one = {"kind": "LITERAL", "value": {"num": 1, "den": 1}}
    return {
        "kind": "DIVIDE",
        "numerator": one,
        "denominator": {
            "kind": "DIVIDE",
            "numerator": one,
            "denominator": inner,
        },
    }


@pytest.mark.usefixtures("no_gcd_worker")
def test_retained_loci_are_admitted_before_the_gcd_worker() -> None:

    def _product(first_frequency: int) -> dict[str, object]:
        return {
            "kind": "MULTIPLY",
            "children": [
                {
                    "kind": "COSINE",
                    "angle": {
                        "coefficients": [
                            first_frequency if axis == 0 else int(index == axis)
                            for axis in range(7)
                        ]
                    },
                }
                for index in range(7)
            ],
        }

    request = TrigonometricRationalSource.model_validate(
        {
            "variables": [f"x{index}" for index in range(7)],
            "expression": {
                "kind": "DIVIDE",
                "numerator": _reciprocal_of_reciprocal(_product(1)),
                "denominator": _reciprocal_of_reciprocal(_product(2)),
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError):
        normalize_trigonometric_rational(request)


@pytest.mark.usefixtures("no_gcd_worker")
def test_monomial_numerator_skips_the_gcd_worker() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "MULTIPLY",
                    "children": [_cosine(1), _cosine(2), _cosine(3)],
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert len(result.numerator.terms) == 1


@pytest.mark.usefixtures("no_gcd_worker")
def test_reduced_quotient_support_is_bounded_before_gcd() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x", "y"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [65, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 65]}},
                    ],
                },
                "denominator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [1, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 1]}},
                    ],
                },
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError, match="support"):
        normalize_trigonometric_rational(request)


def _scaled_sine(scale: int, coefficient: int = 1) -> dict[str, object]:
    return {
        "kind": "MULTIPLY",
        "children": [
            {"kind": "LITERAL", "value": {"num": scale, "den": 1}},
            {"kind": "SINE", "angle": {"coefficients": [coefficient]}},
        ],
    }


@pytest.mark.usefixtures("no_gcd_worker")
def test_proportional_large_scalars_cancel_without_admitted_cross_products() -> None:
    scaled = _scaled_sine(10**3000)
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": scaled,
                "denominator": scaled,
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.numerator.terms[0].exponents == (0,)
    assert result.denominator.terms[0].exponents == (0,)
    assert (
        result.numerator.terms[0].coefficient == result.denominator.terms[0].coefficient
    )
    assert {term.exponents for term in result.denominator_nonzero.terms} == {
        (0,),
        (2,),
    }
    assert all(
        abs(term.coefficient.real.num) < 10 and abs(term.coefficient.imaginary.num) < 10
        for term in result.denominator_nonzero.terms
    )


@pytest.mark.usefixtures("no_gcd_worker")
def test_locus_scalar_units_are_normalized_before_combining() -> None:
    scaled = _scaled_sine(10**3000)
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "DIVIDE",
                    "numerator": scaled,
                    "denominator": scaled,
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.numerator.terms[0].exponents == (0,)
    assert result.denominator.terms[0].exponents == (0,)
    assert {term.exponents for term in result.denominator_nonzero.terms} == {
        (0,),
        (2,),
    }
    assert all(
        abs(term.coefficient.real.num) < 10 and abs(term.coefficient.imaginary.num) < 10
        for term in result.denominator_nonzero.terms
    )


def test_equivalent_locus_factors_are_deduplicated_before_combining() -> None:
    sine = {"kind": "SINE", "angle": {"coefficients": [3000]}}
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "DIVIDE",
                    "numerator": sine,
                    "denominator": sine,
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert result.numerator.terms[0].exponents == (0,)
    assert result.denominator.terms[0].exponents == (0,)
    assert {term.exponents for term in result.denominator_nonzero.terms} == {
        (3000,),
        (-3000,),
    }


@pytest.mark.usefixtures("no_gcd_worker")
def test_reduced_denominator_support_is_bounded_before_gcd() -> None:
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x", "y"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [1, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 1]}},
                    ],
                },
                "denominator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [65, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 65]}},
                    ],
                },
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError, match="support"):
        normalize_trigonometric_rational(request)


def test_coupled_denominator_reduction_reports_typed_resource_admission() -> None:
    """A reduced quotient that exceeds the envelope must fail with a typed error.

    ``sin(65x)sin(65y)/(sin(x)sin(y)cos(x+y))`` cancels to a numerator with
    4225 terms, which is inside the preflight estimate but beyond the admitted
    output support. The reduction must surface the typed resource-admission
    error rather than an untyped model-validation failure.
    """

    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x", "y"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [65, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 65]}},
                    ],
                },
                "denominator": {
                    "kind": "MULTIPLY",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [1, 0]}},
                        {"kind": "SINE", "angle": {"coefficients": [0, 1]}},
                        {
                            "kind": "COSINE",
                            "angle": {"coefficients": [1, 1]},
                        },
                    ],
                },
            },
        }
    )
    with pytest.raises(OperationResourceAdmissionError, match="expansion"):
        normalize_trigonometric_rational(request)


def test_high_degree_sparse_denominator_reduction_stays_within_deadline() -> None:
    """A sparse high-degree quotient must reduce through the fast backend.

    ``sin(4096x)/(cos(x)+2sin(x))`` shares the shifted support of
    ``sin(4096x)/sin(x)`` but does not cancel; its reduced numerator exceeds the
    output envelope. The reduction must return the typed admission error well
    inside the worker lease instead of exhausting the deadline.
    """

    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "SINE", "angle": {"coefficients": [4096]}},
                "denominator": {
                    "kind": "ADD",
                    "children": [
                        {"kind": "COSINE", "angle": {"coefficients": [1]}},
                        {
                            "kind": "MULTIPLY",
                            "children": [
                                {"kind": "LITERAL", "value": {"num": 2, "den": 1}},
                                {
                                    "kind": "SINE",
                                    "angle": {"coefficients": [1]},
                                },
                            ],
                        },
                    ],
                },
            },
        }
    )
    started = time.monotonic()
    with pytest.raises(OperationResourceAdmissionError, match="expansion"):
        normalize_trigonometric_rational(request)
    # The support estimate admits this request, then the GCD worker performs
    # the reduction before output admission rejects the returned pair. This
    # bound measures the reduction and post-reduction rejection completing
    # within the worker lease; it does not establish a pre-worker guard.
    assert time.monotonic() - started < 5.0


def test_univariate_lattice_stride_still_admits_after_fast_backend() -> None:
    """The fast reduction must not regress the accepted ``sin(4096x)/sin(x)``."""

    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "SINE", "angle": {"coefficients": [4096]}},
                "denominator": {"kind": "SINE", "angle": {"coefficients": [1]}},
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    # (z^4096 - z^-4096)/(z - z^-1) has every odd power once.
    assert _coefficients(result.numerator) == dict.fromkeys(range(-4095, 4096, 2), ONE)
    assert _coefficients(result.denominator) == {0: ONE}


def test_reduced_canonical_exponent_is_admitted_before_result_construction() -> None:
    """``sin(4096x)/sin(4095x)`` reduces past the output exponent envelope.

    The reduced numerator reaches exponent 8189, so the request must fail with
    the typed resource-admission error instead of constructing thousands of
    quotient terms and failing model validation afterwards.
    """

    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "SINE", "angle": {"coefficients": [4096]}},
                "denominator": {"kind": "SINE", "angle": {"coefficients": [4095]}},
            },
        }
    )
    started = time.monotonic()
    with pytest.raises(OperationResourceAdmissionError, match="expansion"):
        normalize_trigonometric_rational(request)
    # The GCD worker finishes first; output admission then rejects the reduced
    # quotient. The bound records both phases completing within the lease.
    assert time.monotonic() - started < 5.0


def test_gaussian_gcd_uses_the_field_relation() -> None:
    """Over QQ(i), cos(2x)/(sin(x)+cos(x)) reduces to cos(x)-sin(x)."""
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "COSINE", "angle": {"coefficients": [2]}},
                "denominator": {
                    "kind": "ADD",
                    "children": [
                        {"kind": "SINE", "angle": {"coefficients": [1]}},
                        {"kind": "COSINE", "angle": {"coefficients": [1]}},
                    ],
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    half = Fraction(1, 2)
    assert _coefficients(result.numerator) == {1: (half, half), -1: (half, -half)}
    assert _coefficients(result.denominator) == {0: ONE}
    assert _coefficients(result.denominator_nonzero) == {2: ONE, 0: IMAGINARY_UNIT}


def test_imaginary_flint_terms_keep_their_real_component() -> None:
    """A quotient term ``I*z^e`` must not be folded into the real component."""
    from flint import fmpq_mpoly_ctx

    from jacobian.math.algebra.trigonometric_rational._laurent_gcd_worker import (
        _flint_to_payload,
    )

    ctx = fmpq_mpoly_ctx.get(["z", "I"])
    z, imaginary = ctx.gens()
    payload = _flint_to_payload(z**2 + imaginary * z, 0)
    pairs = {
        support[0]: (real, imag)
        for support, real, imag in zip(
            payload["supports"],
            payload["real_numerators"],
            payload["imag_numerators"],
            strict=True,
        )
    }
    assert pairs[2] == ("1", "0")
    assert pairs[1] == ("0", "1")


def test_locus_union_retains_the_larger_zero_set() -> None:
    """A locus factor dividing another must not replace it in the union.

    The union of zero sets is represented by the factor with the larger zero
    set: ``(1-z^2)`` has zeros at z = +-1, so ``(1-z^2)`` must be retained over
    the smaller ``(1-z)``.
    """
    from jacobian.math.algebra.trigonometric_rational.operations import _combine_loci

    gaussian = (Fraction(1), Fraction())
    larger: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {
        (2,): (-gaussian[0], gaussian[1]),
        (0,): gaussian,
    }
    smaller: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {
        (1,): (-gaussian[0], gaussian[1]),
        (0,): gaussian,
    }
    combined = _combine_loci((larger, smaller), 1)
    assert set(combined) == set(larger)


def test_high_degree_univariate_nondivisor_uses_exact_modular_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cheap exact specialization rejects a sparse degree-6000 nondivisor.

    ``2 + sin(3000*x)`` is not divisible by ``sin(x)``: after multiplying by
    the Laurent unit ``z**3000``, its value at ``z=1`` is exactly 2, while
    ``sin(x)`` vanishes there. The modular remainder is a fast sufficient
    rejection; a zero modular remainder would still require an exact check.
    """
    import sympy

    from jacobian.math.algebra.trigonometric_rational.operations import _divides

    def no_dense_gcd(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("univariate divisibility must not compute a full GCD")

    monkeypatch.setattr(sympy, "cancel", no_dense_gcd)
    sine: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {
        (1,): (Fraction(0), Fraction(1)),
        (-1,): (Fraction(0), Fraction(-1)),
    }
    shared_locus: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {
        (0,): (Fraction(2), Fraction(0)),
        (3000,): (Fraction(0), Fraction(1)),
        (-3000,): (Fraction(0), Fraction(-1)),
    }
    higher_sine: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {
        (6,): (Fraction(0), Fraction(1)),
        (-6,): (Fraction(0), Fraction(-1)),
    }

    assert not _divides(sine, shared_locus)
    assert not _divides(shared_locus, sine)
    assert _divides(sine, higher_sine)


def test_locus_divisibility_uses_the_laurent_ring() -> None:
    """sin(x) divides sin(3000x) in the Laurent ring, so sin(3000x) is the locus.

    The minimal zero-set cover keeps only ``sin(3000x)``, whose zero set
    contains the zeros of ``sin(x)``, instead of multiplying both factors.
    """
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "DIVIDE",
                    "numerator": {"kind": "SINE", "angle": {"coefficients": [3000]}},
                    "denominator": {
                        "kind": "MULTIPLY",
                        "children": [
                            {"kind": "SINE", "angle": {"coefficients": [3000]}},
                            {"kind": "SINE", "angle": {"coefficients": [1]}},
                        ],
                    },
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert _coefficients(result.denominator_nonzero) == {3000: ONE, -3000: MINUS_ONE}


@pytest.mark.parametrize(
    ("degree", "constant", "divisible"),
    [
        (6, 1, True),
        (6, -1, False),
        (4, -1, True),
        (4, 1, False),
        (5, 1, False),
        (6, 2, False),
    ],
)
def test_cosine_locus_divisibility(degree: int, constant: int, divisible: bool) -> None:
    from jacobian.math.algebra.trigonometric_rational.operations import _divides

    # Up to a Laurent unit the divisor is z^2 + 1. Evaluate at i and -i.
    unit = (Fraction(1), Fraction())
    assert (
        _divides(
            {(-1,): unit, (1,): unit},
            {(degree,): unit, (0,): (Fraction(constant), Fraction())},
        )
        is divisible
    )


def test_shared_locus_factor_is_charged_once() -> None:
    """A factor shared by two loci is a single atom of the zero locus.

    For ``1/((P*sin(x))/(P*cos(x)))`` with ``P = 2 + sin(3000*x)`` the two
    division denominators share ``P``; the structural atom decomposition keeps
    one ``P`` so the locus is ``P*sin(x)*cos(x)`` at exponent 3002 instead of
    ``P^2`` at exponent 6002, which would exceed the envelope.
    """
    product = {
        "kind": "ADD",
        "children": [
            {"kind": "LITERAL", "value": {"num": 2, "den": 1}},
            {"kind": "SINE", "angle": {"coefficients": [3000]}},
        ],
    }
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "DIVIDE",
                    "numerator": {
                        "kind": "MULTIPLY",
                        "children": [
                            product,
                            {"kind": "SINE", "angle": {"coefficients": [1]}},
                        ],
                    },
                    "denominator": {
                        "kind": "MULTIPLY",
                        "children": [
                            product,
                            {"kind": "COSINE", "angle": {"coefficients": [1]}},
                        ],
                    },
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    # Independent Laurent multiplication gives this six-term union locus,
    # normalized by its leading coefficient.
    assert {
        term.exponents: term.coefficient.as_fractions()
        for term in result.denominator_nonzero.terms
    } == {
        (3002,): (Fraction(1), Fraction()),
        (2998,): (Fraction(-1), Fraction()),
        (2,): (Fraction(), Fraction(4)),
        (-2,): (Fraction(), Fraction(-4)),
        (-2998,): (Fraction(-1), Fraction()),
        (-3002,): (Fraction(1), Fraction()),
    }


def test_worker_cancels_a_laurent_common_factor_in_the_fallback() -> None:
    """Cancel P = 2 + i(z^3000 - z^-3000) with negative input powers."""
    from jacobian.math.algebra.trigonometric_rational._laurent_gcd_worker import (
        _sympy_cancel,
    )
    from jacobian.math.algebra.trigonometric_rational.operations import (
        _polynomial_from_payload,
    )

    # Expanded P*i(z-z^-1) and P*(z+z^-1), on the same six supports.
    axes = {
        "supports": [[k] for k in (-3001, -2999, -1, 1, 2999, 3001)],
        "real_denominators": ["1"] * 6,
        "imag_denominators": ["1"] * 6,
    }
    left = dict(
        axes,
        real_numerators=["-1", "1", "0", "0", "1", "-1"],
        imag_numerators=["0", "0", "-2", "2", "0", "0"],
    )
    right = dict(
        axes,
        real_numerators=["0", "0", "2", "2", "0", "0"],
        imag_numerators=["-1", "-1", "0", "0", "1", "1"],
    )
    response = _sympy_cancel({"axis": 1, "left": left, "right": right})
    # The monic GCD leaves both cofactors scaled by i*z^-3000.
    assert _polynomial_from_payload(response["left"]) == {
        (-2999,): MINUS_ONE,
        (-3001,): ONE,
    }
    assert _polynomial_from_payload(response["right"]) == {
        (-2999,): IMAGINARY_UNIT,
        (-3001,): IMAGINARY_UNIT,
    }


def test_zero_power_drops_base_factor_atoms() -> None:
    """``1 / (sin(x) ** 0)`` has denominator one and no nonzero restriction.

    A zero exponent gives the constant one, so the base's factor atoms must not
    leak into the nonzero locus and exclude the zeros of ``sin(x)``.
    """
    request = TrigonometricRationalSource.model_validate(
        {
            "variables": ["x"],
            "expression": {
                "kind": "DIVIDE",
                "numerator": {"kind": "LITERAL", "value": {"num": 1, "den": 1}},
                "denominator": {
                    "kind": "POWER",
                    "base": {"kind": "SINE", "angle": {"coefficients": [1]}},
                    "exponent": 0,
                },
            },
        }
    )
    result = normalize_trigonometric_rational(request)
    assert len(result.denominator_nonzero.terms) == 1
