"""Typed examples for function field arithmetic and places."""

from jacobian.math.function_fields._models import (
    FiniteFunctionField,
    FiniteFunctionFieldElement,
    FunctionFieldFiniteValuation,
    FunctionFieldPositiveInfinityValuation,
    PrimeFieldPolynomial,
    PrimeFieldRationalFunction,
)


def rational(
    prime: int, numerator: tuple[int, ...], denominator: tuple[int, ...] = (1,)
) -> PrimeFieldRationalFunction:
    return PrimeFieldRationalFunction(
        numerator=PrimeFieldPolynomial(characteristic=prime, coefficients=numerator),
        denominator=PrimeFieldPolynomial(
            characteristic=prime, coefficients=denominator
        ),
    )


def binary_ratio(
    numerator: tuple[int, ...], denominator: tuple[int, ...] = (1,)
) -> PrimeFieldRationalFunction:
    return rational(2, numerator, denominator)


def mod_five_ratio(
    numerator: tuple[int, ...], denominator: tuple[int, ...] = (1,)
) -> PrimeFieldRationalFunction:
    return rational(5, numerator, denominator)


def rational_field(prime: int = 5) -> FiniteFunctionField:
    return FiniteFunctionField(
        characteristic=prime, defining_polynomial=(rational(prime, (1,)),)
    )


def quadratic_extension(
    branch: tuple[int, ...],
    *,
    characteristic: int = 5,
    denominator: tuple[int, ...] = (1,),
) -> FiniteFunctionField:
    """Present y² = branch / denominator, with coefficients in ascending degree."""
    return FiniteFunctionField(
        characteristic=characteristic,
        defining_polynomial=(
            rational(
                characteristic, tuple(-v % characteristic for v in branch), denominator
            ),
            rational(characteristic, (0,)),
            rational(characteristic, (1,)),
        ),
    )


def square_root_x(prime: int = 5) -> FiniteFunctionField:
    return quadratic_extension((0, 1), characteristic=prime)


def affine_cubic() -> FiniteFunctionField:
    return quadratic_extension((0, 4, 0, 1))


def infinity_cubic(branch: tuple[int, ...] = (0, 1, 0, 4)) -> FiniteFunctionField:
    return quadratic_extension(branch)


def artin_schreier_field() -> FiniteFunctionField:
    return FiniteFunctionField(
        characteristic=2,
        variable="x",
        generator="y",
        defining_polynomial=(
            binary_ratio((0, 1)),
            binary_ratio((1,)),
            binary_ratio((1,)),
        ),
    )


def element(
    field: FiniteFunctionField,
    coordinates: tuple[PrimeFieldRationalFunction, ...],
) -> FiniteFunctionFieldElement:
    return FiniteFunctionFieldElement(field=field, coordinates=coordinates)


def finite_value(
    valuation: FunctionFieldFiniteValuation | FunctionFieldPositiveInfinityValuation,
) -> int:
    assert isinstance(valuation, FunctionFieldFiniteValuation)
    return valuation.value


def _evaluate_polynomial(coefficients: tuple[int, ...], point: int, prime: int) -> int:
    value = 0
    for coefficient in reversed(coefficients):
        value = (value * point + coefficient) % prime
    return value


def evaluate(value: PrimeFieldRationalFunction, point: int) -> int:
    prime = value.characteristic
    numerator = _evaluate_polynomial(value.numerator.coefficients, point, prime)
    denominator = _evaluate_polynomial(value.denominator.coefficients, point, prime)
    assert denominator
    return numerator * pow(denominator, prime - 2, prime) % prime
