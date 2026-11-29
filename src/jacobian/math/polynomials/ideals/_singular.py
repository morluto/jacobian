"""Bounded private Singular adapter for exact ideal operations over ``QQ``."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.canonical import parse_canonical_integer
from jacobian.math._singular import (
    SingularProtocolReader,
    UnsupportedSingularVersionError,
    format_singular_version,
    read_singular_version,
    run_bounded_singular,
    singular_version_preamble,
)
from jacobian.math.polynomials.ideals._models import (
    MAX_OUTPUT_GENERATORS,
    MAX_OUTPUT_TERMS,
    IdealComputationBudget,
)
from jacobian.math.polynomials.values import (
    MAX_POLYNOMIAL_EXPONENT,
    MAX_POLYNOMIAL_TERMS,
    RationalPolynomial,
    RationalPolynomialIdeal,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)

_PROTOCOL_HEADER = "JACOBIAN_SINGULAR_IDEAL_V1"
_COEFFICIENT = re.compile(r"^(0|-?[1-9][0-9]*)(?:/([1-9][0-9]*))?$")
_STDOUT_LIMIT = 512 * 1024

SingularOperation = Literal["radical", "quotient", "saturation"]
SingularFailureReason = Literal[
    "UNAVAILABLE",
    "TIMEOUT",
    "CANCELLED",
    "LIMIT_EXCEEDED",
    "ERROR",
]


class _ResultLimitExceededError(ValueError):
    """The backend returned an exact ideal outside the declared result bound."""


@dataclass(frozen=True, slots=True)
class SingularComputed[ValueT]:
    value: ValueT
    backend_version: str


@dataclass(frozen=True, slots=True)
class SingularFailure:
    outcome: SingularFailureReason
    detail: str


def _singular_polynomial(polynomial: RationalPolynomial) -> str:
    """Encode canonical terms using only fixed internal Singular identifiers."""

    if not polynomial.polynomial.terms:
        return "0"
    if (
        len(polynomial.polynomial.terms) == 1
        and not any(polynomial.polynomial.terms[0].exponents)
        and polynomial.polynomial.terms[0].coefficient.num != 0
    ):
        # Every nonzero constant is the unit in QQ.  Canonical admission may
        # retain a very wide unit coefficient because it is zero-work, but
        # the backend must not materialize that irrelevant integer literal.
        return "(1/1)"
    encoded_terms: list[str] = []
    for term in polynomial.polynomial.terms:
        numerator, denominator = term.coefficient.as_integer_ratio()
        coefficient = f"({numerator}/{denominator})"
        monomial = "*".join(
            f"jv{index + 1}^{exponent}"
            for index, exponent in enumerate(term.exponents)
            if exponent
        )
        encoded_terms.append(f"{coefficient}*{monomial}" if monomial else coefficient)
    return "+".join(encoded_terms)


def _singular_ideal(name: str, ideal: RationalPolynomialIdeal) -> str:
    generators = ",".join(
        _singular_polynomial(generator) for generator in ideal.generators
    )
    return f"ideal {name}={generators};"


def _script(
    operation: SingularOperation,
    left: RationalPolynomialIdeal,
    right: RationalPolynomialIdeal | None,
) -> bytes:
    variable_count = len(left.variables)
    variables = ",".join(f"jv{index + 1}" for index in range(variable_count))
    exponent_fields = '+","+'.join(
        f"string(jacobian_exponents[{index + 1}])" for index in range(variable_count)
    )
    declarations = [_singular_ideal("jacobian_left", left)]
    if operation == "radical":
        operation_line = "ideal jacobian_result=radical(jacobian_left);"
        libs = ['LIB "primdec.lib";']
    elif operation == "saturation":
        if right is None:
            raise ValueError("saturation requires a denominator ideal")
        declarations.append(_singular_ideal("jacobian_right", right))
        operation_line = (
            "list jacobian_sat_result=sat(jacobian_left,jacobian_right); "
            "ideal jacobian_result=jacobian_sat_result[1];"
        )
        libs = ['LIB "elim.lib";']
    else:
        if right is None:
            raise ValueError("quotient requires a divisor ideal")
        declarations.append(_singular_ideal("jacobian_right", right))
        operation_line = "ideal jacobian_result=quotient(jacobian_left,jacobian_right);"
        libs = ['LIB "primdec.lib";']
    source = "\n".join(
        [
            *singular_version_preamble(_PROTOCOL_HEADER),
            *libs,
            "option(redSB);",
            f"ring jacobian_ring=0,({variables}),dp;",
            *declarations,
            operation_line,
            "jacobian_result=std(jacobian_result);",
            "print(size(jacobian_result));",
            "int jacobian_i;",
            "poly jacobian_poly;",
            "intvec jacobian_exponents;",
            "for (jacobian_i=1; jacobian_i<=size(jacobian_result); "
            "jacobian_i=jacobian_i+1)",
            "{",
            '  print("GENERATOR");',
            "  jacobian_poly=jacobian_result[jacobian_i];",
            "  while (jacobian_poly != 0)",
            "  {",
            "    jacobian_exponents=leadexp(jacobian_poly);",
            f'    print(string(leadcoef(jacobian_poly))+"|"+{exponent_fields});',
            "    jacobian_poly=jacobian_poly-lead(jacobian_poly);",
            "  }",
            '  print("END_GENERATOR");',
            "}",
            'print("END");',
            "quit;",
            "",
        ]
    )
    return source.encode("ascii")


def _parse_coefficient(text: str) -> CanonicalRational:
    match = _COEFFICIENT.fullmatch(text)
    if match is None:
        raise ValueError("Singular returned a non-rational coefficient")
    numerator_text, denominator_text = match.groups()
    if len(numerator_text.lstrip("-")) > MAX_CANONICAL_RATIONAL_DIGITS or (
        denominator_text is not None
        and len(denominator_text) > MAX_CANONICAL_RATIONAL_DIGITS
    ):
        raise _ResultLimitExceededError(
            "Singular coefficient exceeds the canonical exact-result digit limit"
        )
    return CanonicalRational.from_fraction(
        Fraction(
            parse_canonical_integer(numerator_text),
            parse_canonical_integer(denominator_text or "1"),
        )
    )


def _parse_term(line: str, variable_count: int) -> RationalPolynomialTerm:
    coefficient_text, separator, exponent_text = line.partition("|")
    if not separator:
        raise ValueError("Singular output contains an invalid term record")
    exponent_parts = exponent_text.split(",")
    if len(exponent_parts) != variable_count:
        raise ValueError("Singular term does not match the declared ring")
    try:
        exponents = tuple(int(part) for part in exponent_parts)
    except ValueError as exc:
        raise ValueError("Singular output contains a non-integer exponent") from exc
    if any(exponent < 0 for exponent in exponents):
        raise ValueError("Singular output contains a negative exponent")
    if any(exponent > MAX_POLYNOMIAL_EXPONENT for exponent in exponents):
        raise _ResultLimitExceededError(
            "Singular exponent exceeds the exact-result representation limit"
        )
    return RationalPolynomialTerm(
        coefficient=_parse_coefficient(coefficient_text),
        exponents=exponents,
    )


def _parse_generator(
    reader: SingularProtocolReader,
    variables: tuple[str, ...],
) -> tuple[RationalPolynomial, int]:
    reader.expect("GENERATOR")
    terms: list[RationalPolynomialTerm] = []
    while True:
        line = reader.pop()
        if line == "END_GENERATOR":
            break
        terms.append(_parse_term(line, len(variables)))
    if len(terms) > MAX_POLYNOMIAL_TERMS:
        raise _ResultLimitExceededError(
            "Singular generator exceeds the exact-result term representation limit"
        )
    return (
        RationalPolynomial(
            variables=variables,
            polynomial=SparseRationalPolynomial(
                terms=tuple(
                    sorted(terms, key=lambda term: term.exponents, reverse=True)
                )
            ),
        ),
        len(terms),
    )


def _parse_output(
    output: bytes,
    *,
    variables: tuple[str, ...],
    budget: IdealComputationBudget,
) -> tuple[RationalPolynomialIdeal, str]:
    try:
        text = output.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Singular output is not ASCII") from exc
    reader = SingularProtocolReader(text.splitlines())
    version_number = read_singular_version(
        reader,
        protocol_header=_PROTOCOL_HEADER,
    )
    try:
        generator_count = int(reader.pop())
    except ValueError as exc:
        raise ValueError("Singular output has invalid numeric metadata") from exc
    if not 0 <= generator_count <= MAX_OUTPUT_GENERATORS:
        raise _ResultLimitExceededError(
            "Singular generator count exceeds the exact-result limit"
        )

    total_terms = 0
    generators: list[RationalPolynomial] = []
    for _ in range(generator_count):
        generator, term_count = _parse_generator(reader, variables)
        generators.append(generator)
        total_terms += term_count
        if total_terms > MAX_OUTPUT_TERMS:
            raise _ResultLimitExceededError(
                "Singular terms exceed the exact-result limit"
            )
    if not generators:
        generators.append(
            RationalPolynomial(
                variables=variables,
                polynomial=SparseRationalPolynomial(terms=()),
            )
        )
    reader.expect("END")
    if not reader.finished():
        raise ValueError("Singular output has invalid trailing data")
    return (
        RationalPolynomialIdeal(variables=variables, generators=tuple(generators)),
        format_singular_version(version_number),
    )


def _minimal_primes_script(source_ideal: RationalPolynomialIdeal) -> bytes:
    """Encode ``minAssGTZE`` and its complete prime-family result.

    The hermetic version preamble runs before any library load or algebra,
    so an unsupported release quits with the typed unavailability protocol
    instead of failing inside the kernel. ``minAssGTZE`` differs from
    ``minAssGTZ`` only on the unit ideal: it returns the empty family rather
    than an invalid unit ``ideal(1)`` entry. That is precisely the empty
    intersection convention needed for a complete minimal-prime result.
    """

    variable_count = len(source_ideal.variables)
    variables = ",".join(f"jv{index + 1}" for index in range(variable_count))
    exponent_fields = '+","+'.join(
        f"string(jacobian_exponents[{index + 1}])" for index in range(variable_count)
    )
    return "\n".join(
        [
            *singular_version_preamble(_PROTOCOL_HEADER),
            'LIB "primdec.lib";',
            "option(redSB);",
            f"ring jacobian_ring=0,({variables}),dp;",
            _singular_ideal("jacobian_source", source_ideal),
            "list jacobian_primes=minAssGTZE(jacobian_source);",
            "print(size(jacobian_primes));",
            "int jacobian_component_index,jacobian_generator_index;",
            "ideal jacobian_component;",
            "poly jacobian_poly;",
            "intvec jacobian_exponents;",
            "for (jacobian_component_index=1; "
            "jacobian_component_index<=size(jacobian_primes); "
            "jacobian_component_index=jacobian_component_index+1)",
            "{",
            '  print("COMPONENT");',
            "  jacobian_component=std(jacobian_primes[jacobian_component_index]);",
            "  print(size(jacobian_component));",
            "  for (jacobian_generator_index=1; "
            "jacobian_generator_index<=size(jacobian_component); "
            "jacobian_generator_index=jacobian_generator_index+1)",
            "  {",
            '    print("GENERATOR");',
            "    jacobian_poly=jacobian_component[jacobian_generator_index];",
            "    while (jacobian_poly != 0)",
            "    {",
            "      jacobian_exponents=leadexp(jacobian_poly);",
            f'      print(string(leadcoef(jacobian_poly))+"|"+{exponent_fields});',
            "      jacobian_poly=jacobian_poly-lead(jacobian_poly);",
            "    }",
            '    print("END_GENERATOR");',
            "  }",
            '  print("END_COMPONENT");',
            "}",
            'print("END");',
            "quit;",
            "",
        ]
    ).encode("ascii")


def _ideal_key(ideal: RationalPolynomialIdeal) -> str:
    """Return the stable public serialization used to order prime families."""

    return ideal.model_dump_json()


def _minimal_primes_stdout_limit(
    source_ideal: RationalPolynomialIdeal,
    budget: IdealComputationBudget,
) -> int:
    """Size the capture ceiling from the admitted exact-result envelope.

    Every family the decoder can admit fits inside these protocol bytes: at
    most ``MAX_OUTPUT_TERMS`` term records, each carrying a
    canonical rational with a signed numerator and denominator of up to
    ``MAX_CANONICAL_RATIONAL_DIGITS`` digits apiece plus one exponent field
    of up to ``len(str(MAX_POLYNOMIAL_EXPONENT))`` digits per ring variable;
    at most ``MAX_OUTPUT_GENERATORS`` generator marker pairs
    across at most that many components with their count lines; and the
    fixed version, top-level count, and end scaffolding. A capture limit
    derived from this admitted envelope lets every admissible worker projection
    reach ``_parse_minimal_primes_output`` intact. This is the limit for the
    one-shot Singular stdout channel, not a byte limit on the mathematical
    result returned by the native operation.
    """

    coefficient_width = (
        1 + MAX_CANONICAL_RATIONAL_DIGITS + 1 + MAX_CANONICAL_RATIONAL_DIGITS
    )
    variable_count = len(source_ideal.variables)
    exponent_width = variable_count * len(str(MAX_POLYNOMIAL_EXPONENT)) + max(
        variable_count - 1, 0
    )
    term_record = coefficient_width + 1 + exponent_width + 1
    generator_scaffolding = len("GENERATOR\n") + len("END_GENERATOR\n")
    component_scaffolding = len("COMPONENT\n") + 3 + len("END_COMPONENT\n")
    scaffolding = len(_PROTOCOL_HEADER) + 1 + 8 + 3 + len("END\n")
    return (
        MAX_OUTPUT_TERMS * term_record
        + MAX_OUTPUT_GENERATORS * (generator_scaffolding + component_scaffolding)
        + scaffolding
    )


def _format_version(version_number: int) -> str:
    major, remainder = divmod(version_number, 10_000)
    minor, patch_code = divmod(remainder, 1_000)
    patch = patch_code // 100
    return f"{major}.{minor}.{patch}"


def _parse_minimal_primes_output(
    output: bytes,
    *,
    variables: tuple[str, ...],
    budget: IdealComputationBudget,
) -> tuple[tuple[RationalPolynomialIdeal, ...], str]:
    """Decode a bounded canonical family of minimal prime ideals."""

    try:
        text = output.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Singular output is not ASCII") from exc
    reader = SingularProtocolReader(text.splitlines())
    version_number = read_singular_version(
        reader,
        protocol_header=_PROTOCOL_HEADER,
    )
    try:
        component_count = int(reader.pop())
    except ValueError as exc:
        raise ValueError("Singular output has invalid numeric metadata") from exc
    if not 0 <= component_count <= MAX_OUTPUT_GENERATORS:
        raise _ResultLimitExceededError(
            "Singular component count exceeds the exact-result limit"
        )

    total_generators = 0
    total_terms = 0
    components: list[RationalPolynomialIdeal] = []
    for _ in range(component_count):
        reader.expect("COMPONENT")
        try:
            generator_count = int(reader.pop())
        except ValueError as exc:
            raise ValueError("Singular output has invalid component metadata") from exc
        if not 0 <= generator_count <= MAX_OUTPUT_GENERATORS:
            raise _ResultLimitExceededError(
                "Singular component generator count exceeds the exact-result limit"
            )
        total_generators += generator_count
        if total_generators > MAX_OUTPUT_GENERATORS:
            raise _ResultLimitExceededError(
                "Singular component generators exceed the exact-result limit"
            )
        generators: list[RationalPolynomial] = []
        for _ in range(generator_count):
            generator, term_count = _parse_generator(reader, variables)
            generators.append(generator)
            total_terms += term_count
            if total_terms > MAX_OUTPUT_TERMS:
                raise _ResultLimitExceededError(
                    "Singular component terms exceed the exact-result limit"
                )
        reader.expect("END_COMPONENT")
        if not generators:
            total_generators += 1
            if total_generators > MAX_OUTPUT_GENERATORS:
                raise _ResultLimitExceededError(
                    "Singular component generators exceed the exact-result limit"
                )
            generators.append(
                RationalPolynomial(
                    variables=variables,
                    polynomial=SparseRationalPolynomial(terms=()),
                )
            )
        components.append(
            RationalPolynomialIdeal(variables=variables, generators=tuple(generators))
        )
    reader.expect("END")
    if not reader.finished():
        raise ValueError("Singular output has invalid trailing data")
    return tuple(sorted(components, key=_ideal_key)), _format_version(version_number)


def _run_singular_job[ValueT](
    budget: IdealComputationBudget,
    wall_seconds: float | None,
    *,
    build_script: Callable[[], bytes],
    parse: Callable[[bytes], tuple[ValueT, str]],
    stdout_limit: int,
    result_name: str,
    encoding_name: str,
) -> SingularComputed[ValueT] | SingularFailure:
    requested = float(budget.wall_seconds if wall_seconds is None else wall_seconds)
    if not math.isfinite(requested) or requested <= 0:
        return SingularFailure(
            "TIMEOUT", "Singular exceeded the declared wall-time limit."
        )
    allowance = min(float(budget.wall_seconds), requested)
    completed = run_bounded_singular(
        build_script(), wall_seconds=allowance, stdout_limit=stdout_limit
    )
    if completed is None:
        return SingularFailure(
            "UNAVAILABLE", "The supported Singular 4.4 backend is not installed."
        )
    if completed.timed_out:
        return SingularFailure(
            "TIMEOUT", "Singular exceeded the declared wall-time limit."
        )
    if completed.cancelled:
        return SingularFailure(
            "CANCELLED", "Singular execution was cancelled before producing a result."
        )
    if completed.stdout_exceeded:
        return SingularFailure(
            "LIMIT_EXCEEDED",
            f"The exact Singular {result_name} exceeds the declared result bound.",
        )
    if completed.stderr_exceeded:
        return SingularFailure(
            "ERROR", "Singular exceeded the diagnostic-output limit."
        )
    if completed.returncode != 0 or completed.stderr:
        return SingularFailure(
            "ERROR", f"Singular failed without producing an exact {result_name}."
        )
    try:
        value, version = parse(completed.stdout)
    except UnsupportedSingularVersionError:
        return SingularFailure(
            "UNAVAILABLE", "The installed Singular release is unsupported."
        )
    except _ResultLimitExceededError:
        return SingularFailure(
            "LIMIT_EXCEEDED",
            f"The exact Singular {result_name} exceeds the declared result bound.",
        )
    except ValueError:
        return SingularFailure(
            "ERROR",
            f"Singular returned an invalid or unsupported {encoding_name} encoding.",
        )
    return SingularComputed(value, version)


def run_singular_ideal_operation(
    operation: SingularOperation,
    left: RationalPolynomialIdeal,
    right: RationalPolynomialIdeal | None,
    budget: IdealComputationBudget,
    *,
    wall_seconds: float | None = None,
) -> SingularComputed[RationalPolynomialIdeal] | SingularFailure:
    """Run one exact ideal operation within the narrower of the two allowances."""
    return _run_singular_job(
        budget,
        wall_seconds,
        build_script=lambda: _script(operation, left, right),
        parse=lambda stdout: _parse_output(
            stdout, variables=left.variables, budget=budget
        ),
        stdout_limit=_STDOUT_LIMIT,
        result_name="ideal",
        encoding_name="result",
    )


def run_singular_minimal_primes(
    source_ideal: RationalPolynomialIdeal,
    budget: IdealComputationBudget,
    *,
    wall_seconds: float | None = None,
) -> SingularComputed[tuple[RationalPolynomialIdeal, ...]] | SingularFailure:
    """Compute minimal primes over QQ within the narrower of the two allowances."""
    return _run_singular_job(
        budget,
        wall_seconds,
        build_script=lambda: _minimal_primes_script(source_ideal),
        parse=lambda stdout: _parse_minimal_primes_output(
            stdout, variables=source_ideal.variables, budget=budget
        ),
        stdout_limit=_minimal_primes_stdout_limit(source_ideal, budget),
        result_name="minimal-prime family",
        encoding_name="minimal-prime",
    )


__all__ = [
    "SingularComputed",
    "SingularFailure",
    "run_singular_ideal_operation",
    "run_singular_minimal_primes",
]
