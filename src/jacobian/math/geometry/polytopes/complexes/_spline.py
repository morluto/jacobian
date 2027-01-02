"""Exact piecewise-polynomial compatibility and bounded spline spaces."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from math import comb, factorial, gcd, lcm
from typing import Any, NoReturn

import sympy as sp
from pydantic import BaseModel

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian._execution import request_checkpoint
from jacobian.canonical import (
    decimal_digit_width,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.geometry.polytopes._models import (
    RationalCoordinateSpace,
    RationalPolytopeVertex,
    RationalVPolytope,
)
from jacobian.math.geometry.polytopes.complexes._models import (
    MAX_COMPLEX_CELLS,
    ComplexPoint,
    GlobalPolynomialProfileResult,
    PieceAssignment,
    PieceCompatibilityRow,
    PiecewiseContinuityProfileResult,
    PiecewiseEvaluationResult,
    PiecewiseFacetSmoothness,
    PiecewisePolynomialAdditionRequest,
    PiecewisePolynomialMultiplicationRequest,
    PiecewisePolynomialResult,
    PiecewisePolynomialScalarMultiplicationRequest,
    PiecewiseSmoothnessRequest,
    PiecewiseSmoothnessResult,
    PolytopalComplexClosureResult,
    SplineCellRefinementLineage,
    SplineCoordinatesRequest,
    SplineCoordinatesResult,
    SplineDimensionRequest,
    SplineDimensionResult,
    SplineEvaluationRequest,
    SplineEvaluationResult,
    SplineRefinementMapRequest,
    SplineRefinementMapResult,
    SplineSpaceResult,
)
from jacobian.math.geometry.polytopes.operations import facet_incidence
from jacobian.math.geometry.polytopes.values import Vertex
from jacobian.math.matrices.values import RationalMatrix
from jacobian.math.polynomials._multiply_kernel import rational_polynomial_multiply
from jacobian.math.polynomials._multiply_models import (
    MAX_MULTIPLY_PRODUCT_WORK,
    _maximum_product_coefficient_digits,
)
from jacobian.math.polynomials.values import (
    MAX_POLYNOMIAL_EXPONENT,
    MAX_POLYNOMIAL_TERMS,
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _reject(code: str, message: str) -> NoReturn:
    raise OperationDomainValidationError(
        location=("piecewise",), code=f"polytopal_complex.{code}", message=message
    )


def _admit_request[RequestModel: BaseModel](
    request: object,
    request_type: type[RequestModel],
    code: str,
    description: str,
) -> RequestModel:
    """Revalidate native request carriers before reading their nested fields."""
    if not isinstance(request, request_type):
        _reject(code, description)
    try:
        payload = request.model_dump(mode="python", warnings=False)
        checked = request_type.model_validate(payload)
    except Exception:
        _reject(code, description)
    if checked.model_dump(mode="python", warnings=False) != payload:
        _reject(code, description)
    return checked


def _poly_symbols(poly: RationalPolynomial) -> tuple[Any, ...]:
    return sp.symbols(" ".join(poly.variables), seq=True) if poly.variables else ()


def _to_poly(poly: RationalPolynomial, symbols: tuple[Any, ...]) -> Any:
    expr = 0
    for term in poly.polynomial.terms:
        value = sp.Rational(term.coefficient.num, term.coefficient.den)
        monomial = sp.Integer(1)
        for symbol, exponent in zip(symbols, term.exponents, strict=True):
            monomial *= symbol**exponent
        expr += value * monomial
    return sp.Poly(expr, *symbols, domain=sp.QQ)


def _from_poly(poly: sp.Poly, variables: tuple[str, ...]) -> RationalPolynomial:
    terms = []
    for exponents, coefficient in sorted(poly.terms(), reverse=True):
        coeff = Fraction(int(coefficient.p), int(coefficient.q))
        if coeff:
            terms.append(
                RationalPolynomialTerm(
                    coefficient=CanonicalRational.from_fraction(coeff),
                    exponents=tuple(int(e) for e in exponents),
                )
            )
    return RationalPolynomial(
        variables=variables, polynomial=SparseRationalPolynomial(terms=tuple(terms))
    )


def _point_values(face: Any) -> tuple[Fraction, ...]:
    return tuple(c.as_fraction() for c in face.coordinates)


def _admit_complex_carrier(
    value: object,
) -> PolytopalComplexClosureResult:
    """Validate canonical carrier shape of a polytopal complex before reading fields."""
    if not isinstance(value, PolytopalComplexClosureResult):
        _reject("complex_type", "expected a canonical polytopal complex")
    try:
        payload = value.model_dump(mode="python", warnings=False)
        canonical = PolytopalComplexClosureResult.model_validate(payload)
    except Exception:
        _reject("complex_malformed", "polytopal complex carriers are malformed")
    if canonical.model_dump(mode="python", warnings=False) != payload:
        _reject("complex_malformed", "polytopal complex must be canonical")
    return canonical


def _admit_complex(
    value: PolytopalComplexClosureResult,
) -> PolytopalComplexClosureResult:
    """Re-establish the complete closure relation at consumer boundaries.

    Closure results are intentionally built with a trusted kernel constructor,
    so native callers can otherwise forge a structurally valid but unrelated
    face ledger.  Reconstructing the source cells from the retained canonical
    vertices checks the complete face, incidence, intersection, and Euler
    claims without trusting any derived field.
    """

    canonical = _admit_complex_carrier(value)
    payload = canonical.model_dump(mode="python", warnings=False)
    try:
        source_count = len(canonical.source_cell_map)
        if source_count > 64:
            _reject("complex_source", "polytopal source presentation is too large")
        source_rows = {
            row.source_index: row.cell_id for row in canonical.source_cell_map
        }
        if tuple(sorted(source_rows)) != tuple(range(source_count)):
            _reject("complex_source", "source-cell transport must be complete")
        cells_by_id = {cell.cell_id: cell for cell in canonical.maximal_cells}
        if set(source_rows.values()) != set(cells_by_id):
            _reject("complex_source", "source-cell transport names unknown cells")
        source_cells: list[RationalVPolytope | None] = [None] * source_count
        space = RationalCoordinateSpace(axes=tuple(canonical.space.axes))
        for cell in canonical.maximal_cells:
            if tuple(sorted(cell.source_indices)) != cell.source_indices or any(
                index < 0 or index >= source_count for index in cell.source_indices
            ):
                _reject("complex_source", "cell provenance indices are malformed")
            vertices = tuple(
                RationalPolytopeVertex(
                    vertex_id=f"v{position:03d}", coordinates=point.coordinates
                )
                for position, point in enumerate(cell.vertices)
            )
            polytope = RationalVPolytope(space=space, vertices=vertices)
            for index in cell.source_indices:
                if source_cells[index] is not None:
                    _reject("complex_source", "source indices must be unique")
                source_cells[index] = polytope
        if any(cell is None for cell in source_cells):
            _reject("complex_source", "cell provenance must cover every source row")
        # Local import avoids the operations/_spline import cycle.
        from jacobian.math.geometry.polytopes.complexes.operations import (
            polytopal_complex_closure,
        )

        rebuilt = polytopal_complex_closure(tuple(source_cells))  # type: ignore[arg-type]
    except OperationDomainValidationError:
        raise
    except OperationResourceAdmissionError:
        raise
    except Exception:
        _reject(
            "complex_malformed", "polytopal complex closure could not be re-established"
        )
    if rebuilt.model_dump(mode="python") != payload:
        _reject(
            "complex_source_mismatch",
            "faces, cells, and closure claims must describe one canonical complex",
        )
    return canonical


def _affine_ideal(face: Any, symbols: tuple[Any, ...]) -> list[Any]:
    points = [_point_values(vertex) for vertex in face.vertices]
    dimension = len(points[0])
    if len(points) == 1:
        normals: list[tuple[Fraction, ...]] = [
            tuple(Fraction(1 if i == j else 0) for i in range(dimension))
            for j in range(dimension)
        ]
    else:
        base = points[0]
        matrix = sp.Matrix(
            [
                [
                    sp.Rational(value.numerator, value.denominator)
                    for value in (point[i] - base[i] for i in range(dimension))
                ]
                for point in points[1:]
            ]
        )
        normals = [
            tuple(Fraction(int(v.p), int(v.q)) for v in vector)
            for vector in matrix.nullspace()
        ]
    return [
        sum(
            sp.Rational(normal[i].numerator, normal[i].denominator)
            * (
                symbols[i]
                - sp.Rational(points[0][i].numerator, points[0][i].denominator)
            )
            for i in range(dimension)
        )
        for normal in normals
    ]


MAX_PIECE_COMPATIBILITY_WORK = 50_000_000
MAX_PIECE_RESULT_DIGITS = 64 * 1024 * 1024
MAX_PIECE_MULTIPLICATION_WORK = 1_000_000
MAX_PIECE_MULTIPLICATION_OUTPUT_DIGITS = 10 * 1024 * 1024
MAX_PIECE_SCALAR_MULTIPLY_OUTPUT_DIGITS = MAX_PIECE_MULTIPLICATION_OUTPUT_DIGITS
"""Decimal-digit ceiling summed over all stored rational components of a product."""
MAX_RATIONAL_SCALAR_DIGITS = 2 * 32_768


def _admit_pieces(
    complex_value: PolytopalComplexClosureResult,
    pieces: tuple[PieceAssignment, ...],
) -> PolytopalComplexClosureResult:
    complex_value = _admit_complex(complex_value)
    if (
        not isinstance(pieces, tuple)
        or not pieces
        or any(not isinstance(row, PieceAssignment) for row in pieces)
    ):
        _reject("piece_type", "pieces must be canonical cell-polynomial assignments")
    try:
        canonical_pieces = tuple(
            PieceAssignment.model_validate(row.model_dump(mode="python"))
            for row in pieces
        )
    except Exception:
        _reject("piece_malformed", "piece assignments must be canonical values")
    if any(
        row.model_dump(mode="python") != source.model_dump(mode="python")
        for row, source in zip(canonical_pieces, pieces, strict=True)
    ):
        _reject("piece_malformed", "piece assignments must be canonical values")
    cells = tuple(cell.cell_id for cell in complex_value.maximal_cells)
    supplied = tuple(sorted(row.cell_id for row in canonical_pieces))
    if supplied != cells or len(set(supplied)) != len(supplied):
        _reject(
            "piece_axis",
            "exactly one polynomial piece is required for every canonical maximal cell",
        )
    variables = canonical_pieces[0].polynomial.variables
    if variables != tuple(complex_value.space.axes):
        _reject(
            "piece_ring", "polynomial variables must equal the complex coordinate axes"
        )
    if any(row.polynomial.variables != variables for row in canonical_pieces):
        _reject(
            "piece_ring", "all pieces must use one identical ordered polynomial ring"
        )
    if len(canonical_pieces) > 16:
        raise OperationResourceAdmissionError(
            location=("pieces",),
            code="polytopal_complex.piece_count",
            message="too many pieces",
        )
    term_count = max(len(row.polynomial.polynomial.terms) for row in canonical_pieces)
    dimension = len(complex_value.space.axes)
    max_degree = max(
        (
            sum(term.exponents)
            for row in canonical_pieces
            for term in row.polynomial.polynomial.terms
        ),
        default=0,
    )
    pair_count = sum(
        len(face.maximal_cell_ids) * (len(face.maximal_cell_ids) - 1) // 2
        for face in complex_value.faces
    )
    if pair_count:
        # Restriction to an affine face can expand a monomial. Admit a complete
        # carrier-sized bound before Groebner reduction starts.
        reduced_term_bound = term_count * comb(max_degree + dimension, dimension)
        if reduced_term_bound > 4_096:
            raise OperationResourceAdmissionError(
                location=("pieces",),
                code="polytopal_complex.compatibility_terms",
                message="reduced compatibility polynomials exceed the admitted term envelope",
            )
        # Charge both polynomial conversion and exact reduction, then admit
        # the complete ledger before creating a SymPy expression.
        work = pair_count * reduced_term_bound * (dimension + 1) ** 3
        if work > MAX_PIECE_COMPATIBILITY_WORK:
            raise OperationResourceAdmissionError(
                location=("complex",),
                code="polytopal_complex.compatibility_work",
                message="piece compatibility reduction exceeds the admitted envelope",
            )
        row_digits = (2 * reduced_term_bound + 8) * MAX_RATIONAL_SCALAR_DIGITS
        estimated_digits = pair_count * row_digits
        if estimated_digits > MAX_PIECE_RESULT_DIGITS:
            raise OperationResourceAdmissionError(
                location=("complex",),
                code="polytopal_complex.compatibility_output",
                message="piece compatibility ledger exceeds the admitted output envelope",
            )
    return complex_value


def _admit_piece_assignments(
    complex_value: PolytopalComplexClosureResult,
    pieces: tuple[PieceAssignment, ...],
) -> PolytopalComplexClosureResult:
    """Admit piece axes and compatibility work on an already checked complex."""
    canonical_pieces = _canonical_piece_assignments(complex_value, pieces)
    term_count = max(len(row.polynomial.polynomial.terms) for row in canonical_pieces)
    dimension = len(complex_value.space.axes)
    max_degree = max(
        (
            sum(term.exponents)
            for row in canonical_pieces
            for term in row.polynomial.polynomial.terms
        ),
        default=0,
    )
    # Restriction to an affine face can expand a monomial.  Admit a complete
    # carrier-sized bound for every reduced polynomial, not just its source
    # term count, before Groebner reduction starts.
    reduced_term_bound = term_count * comb(max_degree + dimension, dimension)
    if reduced_term_bound > 4_096:
        raise OperationResourceAdmissionError(
            location=("pieces",),
            code="polytopal_complex.compatibility_terms",
            message="reduced compatibility polynomials exceed the admitted term envelope",
        )
    pair_count = sum(
        len(face.maximal_cell_ids) * (len(face.maximal_cell_ids) - 1) // 2
        for face in complex_value.faces
    )
    # Charge both polynomial conversion and the exact reduction, then admit
    # the complete ledger before creating a SymPy expression.
    work = pair_count * max(reduced_term_bound, 1) * (dimension + 1) ** 3
    if work > MAX_PIECE_COMPATIBILITY_WORK:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.compatibility_work",
            message="piece compatibility reduction exceeds the admitted envelope",
        )
    row_digits = (2 * reduced_term_bound + 8) * MAX_RATIONAL_SCALAR_DIGITS
    estimated_digits = pair_count * row_digits
    if estimated_digits > MAX_PIECE_RESULT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.compatibility_output",
            message="piece compatibility ledger exceeds the admitted output envelope",
        )
    return complex_value


def _canonical_piece_assignments(
    complex_value: PolytopalComplexClosureResult,
    pieces: tuple[PieceAssignment, ...],
) -> tuple[PieceAssignment, ...]:
    """Validate source-to-cell polynomial axes without computing continuity."""
    if not isinstance(pieces, tuple) or not pieces:
        _reject("piece_type", "pieces must be canonical cell-polynomial assignments")
    if len(pieces) > MAX_COMPLEX_CELLS:
        raise OperationResourceAdmissionError(
            location=("pieces",),
            code="polytopal_complex.piece_count",
            message="too many pieces",
        )
    if any(not isinstance(row, PieceAssignment) for row in pieces):
        _reject("piece_type", "pieces must be canonical cell-polynomial assignments")
    try:
        canonical_pieces = tuple(
            PieceAssignment.model_validate(row.model_dump(mode="python"))
            for row in pieces
        )
    except Exception:
        _reject("piece_malformed", "piece assignments must be canonical values")
    if any(
        row.model_dump(mode="python") != source.model_dump(mode="python")
        for row, source in zip(canonical_pieces, pieces, strict=True)
    ):
        _reject("piece_malformed", "piece assignments must be canonical values")
    cells = tuple(cell.cell_id for cell in complex_value.maximal_cells)
    supplied = tuple(sorted(row.cell_id for row in canonical_pieces))
    if supplied != cells or len(set(supplied)) != len(supplied):
        _reject(
            "piece_axis",
            "exactly one polynomial piece is required for every canonical maximal cell",
        )
    variables = canonical_pieces[0].polynomial.variables
    if variables != tuple(complex_value.space.axes):
        _reject(
            "piece_ring", "polynomial variables must equal the complex coordinate axes"
        )
    if any(row.polynomial.variables != variables for row in canonical_pieces):
        _reject(
            "piece_ring", "all pieces must use one identical ordered polynomial ring"
        )
    return canonical_pieces


def piecewise_polynomial_from_maximal_pieces(
    complex_value: PolytopalComplexClosureResult,
    pieces: tuple[PieceAssignment, ...],
) -> PiecewisePolynomialResult:
    complex_value = _admit_pieces(complex_value, pieces)
    by_id = {row.cell_id: row.polynomial for row in pieces}
    compatibility_faces = tuple(
        face
        for face in complex_value.faces
        if len(face.maximal_cell_ids) >= 2 and face.dimension >= 0
    )
    rows = []
    first_obstruction: tuple[str, RationalPolynomial] | None = None
    if compatibility_faces:
        symbols = _poly_symbols(pieces[0].polynomial)
        needed_cell_ids = {
            cell_id for face in compatibility_faces for cell_id in face.maximal_cell_ids
        }
        polynomials = {
            cell_id: _to_poly(by_id[cell_id], symbols) for cell_id in needed_cell_ids
        }
    else:
        symbols = ()
        polynomials = {}
    for face in compatibility_faces:
        request_checkpoint("during piecewise polynomial shared-face reduction")
        supports = tuple(sorted(face.maximal_cell_ids))
        ideal = _affine_ideal(face, symbols)
        basis = sp.groebner(ideal, *symbols, domain=sp.QQ)
        for first, second in combinations(supports, 2):
            request_checkpoint("during piecewise polynomial shared-face pair reduction")
            difference = polynomials[first] - polynomials[second]
            remainder = basis.reduce(difference.as_expr())[1]
            reduced = _from_poly(
                sp.Poly(remainder, *symbols, domain=sp.QQ),
                tuple(complex_value.space.axes),
            )
            compatible = not remainder
            row = PieceCompatibilityRow(
                first_cell_id=first,
                second_cell_id=second,
                face_id=face.face_id,
                reduced_difference=reduced,
                compatible=compatible,
            )
            rows.append(row)
            if not compatible and first_obstruction is None:
                first_obstruction = (face.face_id, reduced)
    ordered_pieces = tuple(sorted(pieces, key=lambda x: x.cell_id))
    if first_obstruction is not None:
        face_id, difference = first_obstruction
        return PiecewisePolynomialResult(
            complex=complex_value,
            pieces=ordered_pieces,
            compatibility=tuple(rows),
            status="INCOMPATIBLE",
            obstruction_face_id=face_id,
            obstruction_difference=difference,
        )
    return PiecewisePolynomialResult(
        complex=complex_value,
        pieces=ordered_pieces,
        compatibility=tuple(rows),
        status="COMPATIBLE",
    )


def piecewise_polynomial_global_profile(
    function: PiecewisePolynomialResult,
) -> GlobalPolynomialProfileResult:
    """Determine whether full-dimensional cell pieces are one ambient polynomial.

    On a full-dimensional polytope, restriction of a rational polynomial is
    injective. Therefore one piece is the only possible global candidate, and
    exact canonical coefficient equality on every other full-dimensional cell
    is both necessary and sufficient. Lower-dimensional maximal cells are
    rejected because their restrictions do not determine an ambient extension.
    """
    if not isinstance(function, PiecewisePolynomialResult):
        _reject("global_profile_input", "expected a canonical piecewise function")
    try:
        payload = function.model_dump(mode="python")
        function = PiecewisePolynomialResult.model_validate(payload)
    except Exception:
        _reject("global_profile_input", "expected a canonical piecewise function")
    if function.model_dump(mode="python") != payload:
        _reject("global_profile_input", "piecewise function must be canonical")
    if function.status != "COMPATIBLE":
        _reject("global_profile_input", "function must be continuous on its complex")

    # Rebuild geometry and continuity rather than trusting serialized claims.
    canonical_function = piecewise_polynomial_from_maximal_pieces(
        function.complex, function.pieces
    )
    if canonical_function.status != "COMPATIBLE":
        _reject("global_profile_input", "function pieces are not continuous")
    dimension = len(canonical_function.complex.space.axes)
    if any(
        cell.dimension != dimension for cell in canonical_function.complex.maximal_cells
    ):
        _reject(
            "global_profile_dimension",
            "all maximal cells must be full-dimensional to determine an ambient polynomial",
        )

    candidate = canonical_function.pieces[0].polynomial
    is_global = all(
        piece.polynomial == candidate for piece in canonical_function.pieces[1:]
    )
    return GlobalPolynomialProfileResult(
        function=canonical_function,
        status="GLOBAL_POLYNOMIAL" if is_global else "NOT_GLOBAL_POLYNOMIAL",
        polynomial=candidate if is_global else None,
    )


def piecewise_polynomial_add(  # noqa: C901
    request: PiecewisePolynomialAdditionRequest,
) -> PiecewisePolynomialResult:
    """Add two compatible C0 functions on the identical canonical complex."""
    request = _admit_request(
        request,
        PiecewisePolynomialAdditionRequest,
        "addition_type",
        "expected a canonical piecewise-polynomial addition request",
    )
    left, right = request.left, request.right
    try:
        left_payload = left.model_dump(mode="python")
        right_payload = right.model_dump(mode="python")
        left = PiecewisePolynomialResult.model_validate(left_payload)
        right = PiecewisePolynomialResult.model_validate(right_payload)
    except Exception:
        _reject(
            "addition_input",
            "both summands must be canonical piecewise-polynomial values",
        )
    if left_payload != left.model_dump(
        mode="python"
    ) or right_payload != right.model_dump(mode="python"):
        _reject(
            "addition_input",
            "both summands must be canonical piecewise-polynomial values",
        )
    if left.complex.model_dump(mode="python") != right.complex.model_dump(
        mode="python"
    ):
        _reject("addition_complex", "summands must use the identical canonical complex")
    if left.status != "COMPATIBLE" or right.status != "COMPATIBLE":
        _reject(
            "addition_continuity",
            "only compatible C0 piecewise-polynomial functions can be added",
        )

    left_by_id = {piece.cell_id: piece.polynomial for piece in left.pieces}
    right_by_id = {piece.cell_id: piece.polynomial for piece in right.pieces}
    if set(left_by_id) != set(right_by_id) or not left_by_id:
        _reject(
            "addition_piece_axis", "summands must assign exactly the same maximal cells"
        )
    if any(
        left_by_id[cell].variables != right_by_id[cell].variables for cell in left_by_id
    ):
        _reject(
            "addition_piece_ring",
            "summand pieces must use the same ordered polynomial ring",
        )

    # Preflight the exact union support and every rational sum before any
    # coefficient arithmetic or compatibility reduction is performed.
    max_piece_term_count = 0
    output_digit_bound = 0
    maximum_degree = 0
    for cell_id in sorted(left_by_id):
        first = left_by_id[cell_id].polynomial.terms
        second = right_by_id[cell_id].polynomial.terms
        first_by_exponent = {term.exponents: term.coefficient for term in first}
        second_by_exponent = {term.exponents: term.coefficient for term in second}
        exponents = first_by_exponent.keys() | second_by_exponent.keys()
        surviving_term_count = 0
        for exponent in exponents:
            left_coefficient = first_by_exponent.get(exponent)
            right_coefficient = second_by_exponent.get(exponent)
            if (
                left_coefficient is not None
                and right_coefficient is not None
                and left_coefficient.num == -right_coefficient.num
                and left_coefficient.den == right_coefficient.den
            ):
                # Canonical reduced form makes exact cancellation an equality
                # test on the components. The zero sum never enters the
                # output, so the growth bound does not apply.
                continue
            surviving_term_count += 1
            maximum_degree = max(maximum_degree, sum(exponent))
            if left_coefficient is not None and right_coefficient is not None:
                numerator_digits = (
                    max(
                        _decimal_digits_upper(left_coefficient.num)
                        + _decimal_digits_upper(right_coefficient.den),
                        _decimal_digits_upper(right_coefficient.num)
                        + _decimal_digits_upper(left_coefficient.den),
                    )
                    + 1
                )
                denominator_digits = _decimal_digits_upper(
                    left_coefficient.den
                ) + _decimal_digits_upper(right_coefficient.den)
                if (
                    max(numerator_digits, denominator_digits)
                    > MAX_CANONICAL_RATIONAL_DIGITS
                ):
                    raise OperationResourceAdmissionError(
                        location=("pieces", cell_id),
                        code="polytopal_complex.addition_scalar_growth",
                        message="a sum coefficient may exceed the canonical rational digit envelope",
                    )
                output_digit_bound += numerator_digits + denominator_digits
            elif left_coefficient is not None:
                output_digit_bound += _decimal_digits_upper(
                    left_coefficient.num
                ) + _decimal_digits_upper(left_coefficient.den)
            elif right_coefficient is not None:
                output_digit_bound += _decimal_digits_upper(
                    right_coefficient.num
                ) + _decimal_digits_upper(right_coefficient.den)
            else:
                raise ArithmeticError("sum support disagrees with its operand union")
        if surviving_term_count > MAX_POLYNOMIAL_TERMS:
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.addition_terms",
                message=f"a sum piece may contain at most {MAX_POLYNOMIAL_TERMS} terms",
            )
        max_piece_term_count = max(max_piece_term_count, surviving_term_count)
    if output_digit_bound > MAX_PIECE_RESULT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("pieces",),
            code="polytopal_complex.addition_output",
            message="the sum polynomial output exceeds the admitted digit envelope",
        )

    dimension = len(left.complex.space.axes)
    pair_count = sum(
        len(face.maximal_cell_ids) * (len(face.maximal_cell_ids) - 1) // 2
        for face in left.complex.faces
    )
    if pair_count:
        reduced_terms = max_piece_term_count * comb(
            maximum_degree + dimension, dimension
        )
        if reduced_terms > 4_096:
            raise OperationResourceAdmissionError(
                location=("pieces",),
                code="polytopal_complex.addition_compatibility_terms",
                message="the sum's reduced compatibility polynomials exceed the admitted term envelope",
            )
        aggregate_work = 3 * pair_count * max(reduced_terms, 1) * (dimension + 1) ** 3
        if aggregate_work > MAX_PIECE_COMPATIBILITY_WORK:
            raise OperationResourceAdmissionError(
                location=("complex",),
                code="polytopal_complex.addition_work",
                message="input validation and sum compatibility exceed the admitted work envelope",
            )

    left_checked = piecewise_polynomial_from_maximal_pieces(left.complex, left.pieces)
    right_checked = piecewise_polynomial_from_maximal_pieces(
        right.complex, right.pieces
    )
    if left_checked.status != "COMPATIBLE" or right_checked.status != "COMPATIBLE":
        _reject("addition_continuity", "summand compatibility claims must be exact")
    if tuple(
        (row.first_cell_id, row.second_cell_id, row.face_id)
        for row in left_checked.compatibility
    ) != tuple(
        (row.first_cell_id, row.second_cell_id, row.face_id)
        for row in right_checked.compatibility
    ):
        _reject(
            "addition_compatibility_profile",
            "summands do not share one canonical interface profile",
        )

    sum_pieces = []
    for cell_id in sorted(left_by_id):
        first_coefficients = {
            term.exponents: term.coefficient.as_fraction()
            for term in left_by_id[cell_id].polynomial.terms
        }
        second_coefficients = {
            term.exponents: term.coefficient.as_fraction()
            for term in right_by_id[cell_id].polynomial.terms
        }
        terms = []
        for exponent in sorted(
            first_coefficients.keys() | second_coefficients.keys(), reverse=True
        ):
            coefficient = first_coefficients.get(
                exponent, Fraction(0)
            ) + second_coefficients.get(exponent, Fraction(0))
            if coefficient:
                terms.append(
                    RationalPolynomialTerm(
                        coefficient=CanonicalRational.from_fraction(coefficient),
                        exponents=exponent,
                    )
                )
        sum_pieces.append(
            PieceAssignment(
                cell_id=cell_id,
                polynomial=RationalPolynomial(
                    variables=left_by_id[cell_id].variables,
                    polynomial=SparseRationalPolynomial(terms=tuple(terms)),
                ),
            )
        )
    # Normal-form restriction is linear. Since both input ledgers have been
    # recomputed and every row is zero, the sum has the same exact zero ledger.
    return PiecewisePolynomialResult(
        complex=left_checked.complex,
        pieces=tuple(sum_pieces),
        compatibility=left_checked.compatibility,
        status="COMPATIBLE",
    )


def piecewise_polynomial_scalar_multiply(  # noqa: C901
    request: PiecewisePolynomialScalarMultiplicationRequest,
) -> PiecewisePolynomialResult:
    """Scale one compatible piecewise polynomial over QQ exactly.

    Compatibility is reconstructed from the supplied cell polynomials, so a
    serialized caller status or ledger is never treated as a proof.  Rational
    coefficient heights and the complete output are admitted before products
    are materialized.
    """
    if not isinstance(request, PiecewisePolynomialScalarMultiplicationRequest):
        _reject(
            "scalar_multiplication_type", "expected a scalar multiplication request"
        )
    try:
        request_payload = request.model_dump(mode="python")
        request = PiecewisePolynomialScalarMultiplicationRequest.model_validate(
            request_payload
        )
    except Exception:
        _reject("scalar_multiplication_input", "request fields must be canonical")
    if request_payload != request.model_dump(mode="python"):
        _reject("scalar_multiplication_input", "request fields must be canonical")
    function = request.function
    try:
        payload = function.model_dump(mode="python")
        function = PiecewisePolynomialResult.model_validate(payload)
    except Exception:
        _reject(
            "scalar_multiplication_input",
            "expected a canonical piecewise-polynomial value",
        )
    if payload != function.model_dump(mode="python"):
        _reject(
            "scalar_multiplication_input",
            "piecewise-polynomial value must be canonical",
        )
    if function.status != "COMPATIBLE":
        _reject(
            "scalar_multiplication_continuity",
            "only compatible functions can be scaled",
        )
    scalar = request.scalar.as_fraction()
    # Canonical rationals bound each component separately. Cross-cancel
    # before pricing products; units add no width and zero emits no term.
    output_digits = 0
    for piece in function.pieces:
        for term in piece.polynomial.polynomial.terms:
            if not scalar or not term.coefficient.num:
                continue
            coefficient_value = term.coefficient
            numerator_gcd = gcd(abs(coefficient_value.num), scalar.denominator)
            denominator_gcd = gcd(coefficient_value.den, abs(scalar.numerator))
            numerator_digits = _scalar_product_component_width(
                coefficient_value.num // numerator_gcd,
                scalar.numerator // denominator_gcd,
            )
            denominator_digits = _scalar_product_component_width(
                coefficient_value.den // denominator_gcd,
                scalar.denominator // numerator_gcd,
            )
            if (
                max(numerator_digits, denominator_digits)
                > MAX_CANONICAL_RATIONAL_DIGITS
            ):
                raise OperationResourceAdmissionError(
                    location=("scalar",),
                    code="polytopal_complex.scalar_multiplication_growth",
                    message="a scaled coefficient may exceed the canonical rational digit envelope",
                )
            output_digits += numerator_digits + denominator_digits
    if output_digits > MAX_PIECE_SCALAR_MULTIPLY_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("function",),
            code="polytopal_complex.scalar_multiplication_output",
            message="scaled piecewise-polynomial output exceeds the admitted envelope",
        )
    checked = piecewise_polynomial_from_maximal_pieces(
        function.complex, function.pieces
    )
    if checked.status != "COMPATIBLE":
        _reject(
            "scalar_multiplication_continuity",
            "function continuity claims must be exact",
        )
    pieces: list[Any] = []
    for piece in checked.pieces:
        scaled_terms: list[RationalPolynomialTerm] = []
        for term in piece.polynomial.polynomial.terms:
            coefficient = term.coefficient.as_fraction() * scalar
            if coefficient:
                scaled_terms.append(
                    RationalPolynomialTerm(
                        coefficient=CanonicalRational.from_fraction(coefficient),
                        exponents=term.exponents,
                    )
                )
        pieces.append(
            PieceAssignment(
                cell_id=piece.cell_id,
                polynomial=RationalPolynomial(
                    variables=piece.polynomial.variables,
                    polynomial=SparseRationalPolynomial(terms=tuple(scaled_terms)),
                ),
            )
        )
    # Scalar multiplication is linear on every shared-face restriction, so
    # the exact zero compatibility rows remain zero, including for scalar 0.
    return PiecewisePolynomialResult(
        complex=checked.complex,
        pieces=tuple(pieces),
        compatibility=checked.compatibility,
        status="COMPATIBLE",
    )


def piecewise_polynomial_multiply(  # noqa: C901
    request: PiecewisePolynomialMultiplicationRequest,
) -> PiecewisePolynomialResult:
    """Multiply two compatible functions cellwise on one exact complex.

    Restriction to a shared face is a ring homomorphism, so products of two
    functions with equal restrictions again have equal restrictions. The
    returned ledger records those exact zero differences after both source
    ledgers have been recomputed.
    """
    request = _admit_request(
        request,
        PiecewisePolynomialMultiplicationRequest,
        "multiplication_type",
        "expected a canonical piecewise-polynomial multiplication request",
    )
    left, right = request.left, request.right
    try:
        left_payload = left.model_dump(mode="python")
        right_payload = right.model_dump(mode="python")
        left = PiecewisePolynomialResult.model_validate(left_payload)
        right = PiecewisePolynomialResult.model_validate(right_payload)
    except Exception:
        _reject(
            "multiplication_input",
            "both factors must be canonical piecewise-polynomial values",
        )
    if left_payload != left.model_dump(
        mode="python"
    ) or right_payload != right.model_dump(mode="python"):
        _reject(
            "multiplication_input",
            "both factors must be canonical piecewise-polynomial values",
        )
    if left.complex.model_dump(mode="python") != right.complex.model_dump(
        mode="python"
    ):
        _reject(
            "multiplication_complex", "factors must use the identical canonical complex"
        )
    if left.status != "COMPATIBLE" or right.status != "COMPATIBLE":
        _reject(
            "multiplication_continuity",
            "only compatible C0 piecewise-polynomial functions can be multiplied",
        )

    left_by_id = {piece.cell_id: piece.polynomial for piece in left.pieces}
    right_by_id = {piece.cell_id: piece.polynomial for piece in right.pieces}
    if set(left_by_id) != set(right_by_id) or not left_by_id:
        _reject(
            "multiplication_piece_axis",
            "factors must assign exactly the same maximal cells",
        )
    if any(
        left_by_id[cell].variables != right_by_id[cell].variables for cell in left_by_id
    ):
        _reject(
            "multiplication_piece_ring",
            "factor pieces must use the same ordered polynomial ring",
        )

    # Preflight aggregate sparse convolution work, support, degree, coefficient
    # height, and serialized output before multiplying any cell polynomials.
    maximum_result_terms = 0
    maximum_coefficient_digits = 1
    maximum_dimension = 0
    aggregate_convolution_work = 0
    for cell_id in sorted(left_by_id):
        first = left_by_id[cell_id]
        second = right_by_id[cell_id]
        first_terms = first.polynomial.terms
        second_terms = second.polynomial.terms
        convolution_work = len(first_terms) * len(second_terms)
        aggregate_convolution_work += convolution_work
        maximum_dimension = max(maximum_dimension, len(first.variables))
        if aggregate_convolution_work > MAX_PIECE_MULTIPLICATION_WORK:
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.multiplication_work",
                message="aggregate piecewise polynomial convolution exceeds the admitted work envelope",
            )
        if convolution_work > MAX_MULTIPLY_PRODUCT_WORK:
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.multiplication_work",
                message="one piece polynomial convolution exceeds the admitted work envelope",
            )
        maximum_exponents = tuple(
            max((term.exponents[axis] for term in first_terms), default=0)
            + max((term.exponents[axis] for term in second_terms), default=0)
            for axis in range(len(first.variables))
        )
        if any(exponent > MAX_POLYNOMIAL_EXPONENT for exponent in maximum_exponents):
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.multiplication_exponent",
                message="a product exponent exceeds the canonical polynomial limit",
            )
        support_bound = 1
        for exponent in maximum_exponents:
            support_bound *= exponent + 1
        result_term_bound = min(convolution_work, support_bound)
        if result_term_bound > MAX_POLYNOMIAL_TERMS:
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.multiplication_terms",
                message="a product piece may exceed the canonical polynomial term limit",
            )
        maximum_result_terms = max(maximum_result_terms, result_term_bound)
        coefficient_digits = _maximum_product_coefficient_digits(first, second)
        if coefficient_digits > MAX_CANONICAL_RATIONAL_DIGITS:
            raise OperationResourceAdmissionError(
                location=("pieces", cell_id),
                code="polytopal_complex.multiplication_scalar_growth",
                message="a product coefficient may exceed the canonical rational digit limit",
            )
        maximum_coefficient_digits = max(maximum_coefficient_digits, coefficient_digits)

    pair_count = sum(
        len(face.maximal_cell_ids) * (len(face.maximal_cell_ids) - 1) // 2
        for face in left.complex.faces
    )
    compatibility_term_bound = maximum_result_terms * comb(
        max(
            (
                sum(term.exponents)
                for polynomial in left_by_id.values()
                for term in polynomial.polynomial.terms
            ),
            default=0,
        )
        + max(
            (
                sum(term.exponents)
                for polynomial in right_by_id.values()
                for term in polynomial.polynomial.terms
            ),
            default=0,
        )
        + maximum_dimension,
        maximum_dimension,
    )
    compatibility_work = (
        3 * pair_count * max(compatibility_term_bound, 1) * (maximum_dimension + 1) ** 3
    )
    if compatibility_work > MAX_PIECE_COMPATIBILITY_WORK:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.multiplication_compatibility_work",
            message="product compatibility validation exceeds the admitted work envelope",
        )

    # The product ledger stores two reduced rational components per retained
    # term coefficient and at most max_exponent_digits decimal digits per
    # exponent. The zero compatibility ledger, cell IDs, and transported
    # complex are fixed-cardinality structural data admitted by the complex
    # and work envelopes above; transport byte policy is enforced downstream.
    max_exponent_digits = 5
    result_term_count = len(left_by_id) * maximum_result_terms
    product_output_digit_bound = result_term_count * (
        2 * maximum_coefficient_digits + maximum_dimension * max_exponent_digits
    )
    if product_output_digit_bound > MAX_PIECE_MULTIPLICATION_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("pieces",),
            code="polytopal_complex.multiplication_output",
            message="piecewise polynomial product may exceed the admitted digit envelope",
        )

    left_checked = piecewise_polynomial_from_maximal_pieces(left.complex, left.pieces)
    right_checked = piecewise_polynomial_from_maximal_pieces(
        right.complex, right.pieces
    )
    if left_checked.status != "COMPATIBLE" or right_checked.status != "COMPATIBLE":
        _reject(
            "multiplication_continuity",
            "factor compatibility claims must be exact",
        )
    profile = tuple(
        (row.first_cell_id, row.second_cell_id, row.face_id)
        for row in left_checked.compatibility
    )
    if profile != tuple(
        (row.first_cell_id, row.second_cell_id, row.face_id)
        for row in right_checked.compatibility
    ):
        _reject(
            "multiplication_compatibility_profile",
            "factors do not share one canonical interface profile",
        )

    product_pieces = tuple(
        PieceAssignment(
            cell_id=cell_id,
            polynomial=rational_polynomial_multiply(
                left_by_id[cell_id], right_by_id[cell_id]
            ),
        )
        for cell_id in sorted(left_by_id)
    )
    variables = product_pieces[0].polynomial.variables
    zero = RationalPolynomial(
        variables=variables,
        polynomial=SparseRationalPolynomial(terms=()),
    )
    compatibility = tuple(
        PieceCompatibilityRow(
            first_cell_id=row.first_cell_id,
            second_cell_id=row.second_cell_id,
            face_id=row.face_id,
            reduced_difference=zero,
            compatible=True,
        )
        for row in left_checked.compatibility
    )
    return PiecewisePolynomialResult(
        complex=left_checked.complex,
        pieces=product_pieces,
        compatibility=compatibility,
        status="COMPATIBLE",
    )


def _contains(cell: Any, point: tuple[Fraction, ...]) -> bool:
    vertices = tuple(Vertex(coordinates=vertex.coordinates) for vertex in cell.vertices)
    profile = facet_incidence(vertices, cell.dimension)
    return all(
        sum(
            a.as_fraction() * x
            for a, x in zip(facet.halfspace.coefficients, point, strict=True)
        )
        <= facet.halfspace.offset.as_fraction()
        for facet in profile.facets
    )


def piecewise_polynomial_evaluate(
    function: PiecewisePolynomialResult, point: ComplexPoint
) -> PiecewiseEvaluationResult:
    if not isinstance(function, PiecewisePolynomialResult) or not isinstance(
        point, ComplexPoint
    ):
        _reject("evaluation_type", "evaluation requires a canonical function and point")
    function_complex = _admit_pieces(function.complex, function.pieces)
    if function.status != "COMPATIBLE":
        _reject(
            "incompatible_function",
            "an incompatible piecewise function cannot be evaluated",
        )
    canonical_function = piecewise_polynomial_from_maximal_pieces(
        function_complex, function.pieces
    )
    if canonical_function != function:
        _reject(
            "function_source_mismatch",
            "piecewise status and compatibility ledger must match the source pieces",
        )
    function = canonical_function
    try:
        point = ComplexPoint.model_validate(point.model_dump(mode="python"))
    except Exception:
        _reject("point_shape", "evaluation point must be a canonical complex point")
    if len(point.coordinates) != len(function_complex.space.axes):
        _reject("point_axis", "evaluation point must use the complex coordinate axis")
    values = tuple(c.as_fraction() for c in point.coordinates)
    cells = tuple(
        cell for cell in function_complex.maximal_cells if _contains(cell, values)
    )
    if not cells:
        return PiecewiseEvaluationResult(
            function=function,
            status="OUTSIDE_SUPPORT",
            point=point,
            containing_cell_ids=(),
            value=None,
        )
    by_id = {row.cell_id: row.polynomial for row in function.pieces}
    symbols = _poly_symbols(function.pieces[0].polynomial)
    evaluated = []
    substitutions = {
        symbol: sp.Rational(value.numerator, value.denominator)
        for symbol, value in zip(symbols, values, strict=True)
    }
    for cell in cells:
        _admit_evaluation_growth(by_id[cell.cell_id], values)
        poly = _to_poly(by_id[cell.cell_id], symbols)
        result = poly.as_expr().subs(substitutions)
        rational = sp.Rational(result)
        evaluated.append(Fraction(int(rational.p), int(rational.q)))
    if any(value != evaluated[0] for value in evaluated[1:]):
        raise ArithmeticError("compatible pieces disagree at a common boundary point")
    return PiecewiseEvaluationResult(
        function=function,
        status="EVALUATED",
        point=point,
        containing_cell_ids=tuple(cell.cell_id for cell in cells),
        value=CanonicalRational.from_fraction(evaluated[0]),
    )


def _integer_digits(value: int) -> int:
    return len(str(abs(value)))


def _admit_evaluation_growth(
    polynomial: RationalPolynomial, values: tuple[Fraction, ...]
) -> None:
    """Bound exact substitution and rational aggregation before SymPy work."""

    term_bounds: list[tuple[int, int]] = []
    for term in polynomial.polynomial.terms:
        if any(
            value.numerator == 0 and exponent > 0
            for value, exponent in zip(values, term.exponents, strict=True)
        ):
            continue
        numerator_digits = _integer_digits(term.coefficient.num)
        denominator_digits = _integer_digits(term.coefficient.den)
        for value, exponent in zip(values, term.exponents, strict=True):
            numerator_digits += exponent * _integer_digits(value.numerator)
            denominator_digits += exponent * _integer_digits(value.denominator)
        term_bounds.append((numerator_digits, denominator_digits))
    if not term_bounds:
        return
    denominator_digits = sum(bound[1] for bound in term_bounds)
    numerator_digits = (
        max(
            numerator + denominator_digits - denominator
            for numerator, denominator in term_bounds
        )
        + len(str(len(term_bounds)))
        + 1
    )
    if max(numerator_digits, denominator_digits) > MAX_CANONICAL_RATIONAL_DIGITS:
        raise OperationResourceAdmissionError(
            location=("point",),
            code="polytopal_complex.evaluation_growth",
            message=(
                "piecewise polynomial evaluation exceeds the canonical rational "
                "output envelope"
            ),
        )


def _monomials(dimension: int, degree: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        sorted(
            (
                exponents
                for exponents in product(range(degree + 1), repeat=dimension)
                if sum(exponents) <= degree
            ),
            reverse=True,
        )
    )


def _facet_remainder_dimension(dimension: int, degree: int, smoothness: int) -> int:
    """Count degree-bounded monomials modulo a facet equation to power r+1."""
    normal_orders = range(min(degree, smoothness) + 1)
    return sum(
        comb(dimension - 1 + degree - normal_order, dimension - 1)
        for normal_order in normal_orders
    )


def _linear_form(face: Any, symbols: tuple[Any, ...]) -> Any:
    ideal = _affine_ideal(face, symbols)
    if len(ideal) != 1:
        _reject(
            "spline_facet",
            "every interior spline interface must be a codimension-one facet",
        )
    return sp.Poly(ideal[0], *symbols, domain=sp.QQ)


def piecewise_polynomial_smoothness(
    request: PiecewiseSmoothnessRequest,
) -> PiecewiseSmoothnessResult:
    """Return exact C^r orders on every interior facet of a piecewise polynomial."""
    if not isinstance(request, PiecewiseSmoothnessRequest):
        _reject("smoothness_request", "expected a canonical smoothness request")
    try:
        request = PiecewiseSmoothnessRequest.model_validate(
            request.model_dump(mode="python", warnings=False), strict=True
        )
    except (AttributeError, TypeError, ValueError):
        _reject(
            "smoothness_request", "request fields must satisfy the smoothness schema"
        )
    function = request.function
    _require_pure_complex(function.complex)
    function = piecewise_polynomial_from_maximal_pieces(
        function.complex, function.pieces
    )
    facets = _facet_smoothness(function, request.max_smoothness)
    return PiecewiseSmoothnessResult(
        function=function,
        max_smoothness=request.max_smoothness,
        facets=facets,
        smoothness=min(
            (row.smoothness for row in facets), default=request.max_smoothness
        ),
    )


def piecewise_polynomial_continuity_profile(
    complex_value: PolytopalComplexClosureResult,
    pieces: tuple[PieceAssignment, ...],
    max_smoothness: int,
) -> PiecewiseContinuityProfileResult:
    """Compute shared-face restrictions and facet orders from maximal-cell pieces."""
    request_checkpoint("before continuity profile admission")
    if type(max_smoothness) is not int:
        _reject(
            "continuity_max_smoothness_type",
            "max_smoothness must be an exact integer",
        )
    if max_smoothness < 0 or max_smoothness > 4:
        _reject(
            "continuity_max_smoothness_range",
            "max_smoothness must be in [0, 4]",
        )
    complex_value = _admit_complex_carrier(complex_value)
    _require_pure_complex(complex_value)
    request_checkpoint("before continuity profile compatibility reduction")
    function = piecewise_polynomial_from_maximal_pieces(complex_value, pieces)
    request_checkpoint("before continuity profile facet smoothness")
    facets = _facet_smoothness(function, max_smoothness)
    request_checkpoint("before continuity profile result construction")
    return PiecewiseContinuityProfileResult(
        complex=function.complex,
        function=function,
        max_smoothness=max_smoothness,
        facets=facets,
        smoothness=min((row.smoothness for row in facets), default=max_smoothness),
    )


def _require_pure_complex(complex_value: PolytopalComplexClosureResult) -> None:
    if any(
        cell.dimension != complex_value.dimension
        for cell in complex_value.maximal_cells
    ):
        _reject("smoothness_purity", "facet smoothness profiles require a pure complex")


def _facet_smoothness(
    function: PiecewisePolynomialResult, max_smoothness: int
) -> tuple[PiecewiseFacetSmoothness, ...]:
    complex_value = function.complex
    cells = {row.cell_id: row.polynomial for row in function.pieces}
    dimension = complex_value.dimension
    facets = tuple(
        face
        for face in complex_value.faces
        if face.dimension == dimension - 1 and len(face.maximal_cell_ids) == 2
    )
    term_count = max((len(poly.polynomial.terms) for poly in cells.values()), default=1)
    work = len(facets) * term_count * (dimension + 1) ** 3 * (max_smoothness + 1)
    if work > MAX_PIECE_COMPATIBILITY_WORK:
        raise OperationResourceAdmissionError(
            location=("function",),
            code="polytopal_complex.smoothness_work",
            message="facet smoothness reduction exceeds the admitted envelope",
        )
    symbols = _poly_symbols(next(iter(cells.values())))
    rows: list[PiecewiseFacetSmoothness] = []
    for face in facets:
        request_checkpoint("during facet smoothness profile")
        first, second = face.maximal_cell_ids
        difference = _to_poly(cells[first], symbols) - _to_poly(cells[second], symbols)
        defining_form = _linear_form(face, symbols)
        order_found = -1
        for order in range(max_smoothness + 1):
            request_checkpoint("during facet smoothness divisibility check")
            _, remainder = sp.div(difference, defining_form ** (order + 1))
            if not remainder.is_zero:
                break
            order_found = order
        rows.append(
            PiecewiseFacetSmoothness(
                first_cell_id=first,
                second_cell_id=second,
                face_id=face.face_id,
                smoothness=order_found,
            )
        )
    return tuple(rows)


MAX_SPLINE_CONSTRAINT_CELLS = 1_048_576
MAX_SPLINE_RESULT_CELLS = 1_000_000
MAX_SPLINE_RESULT_DIGITS = 64 * 1024 * 1024
MAX_SPLINE_SCALAR_DIGITS = 2 * 32_768
MAX_SPLINE_DIMENSION_CONSTRAINT_CELLS = 1_048_576
MAX_SPLINE_DIMENSION_RANK_WORK = 32_000_000
MAX_SPLINE_DIMENSION_INTERMEDIATE_DIGITS = 32_768
MAX_SPLINE_DIMENSION_OUTPUT_DIGITS = 10 * 1024 * 1024
"""Decimal-digit ceiling summed over stored rational cells of the matrix."""
MAX_SPLINE_DIMENSION_INTERMEDIATE_BYTES = 512 * 1024 * 1024
MAX_SPLINE_COORDINATE_OUTPUT_DIGITS = 16 * 1024 * 1024
MAX_SPLINE_REFINEMENT_MAP_WORK = 32_000_000
MAX_SPLINE_REFINEMENT_RESULT_CELLS = 1_000_000
MAX_SPLINE_REFINEMENT_MAP_OUTPUT_DIGITS = 64 * 1024 * 1024


def _admit_spline(
    complex_value: PolytopalComplexClosureResult, degree: int, smoothness: int
) -> tuple[PolytopalComplexClosureResult, tuple[Any, ...], int]:
    complex_value = _admit_complex(complex_value)
    if type(degree) is not int or type(smoothness) is not int:
        _reject(
            "spline_type",
            "spline degree and smoothness must be exact integers",
        )
    if degree < 0 or degree > 12 or smoothness < -1 or smoothness > 4:
        _reject(
            "spline_parameters",
            "degree must be in [0, 12] and smoothness must be in [-1, 4]",
        )
    if any(
        not isinstance(axis, str) or not axis.strip()
        for axis in complex_value.space.axes
    ):
        _reject("spline_axes", "complex coordinate axes must be nonempty symbols")
    cells = tuple(sorted(complex_value.maximal_cells, key=lambda cell: cell.cell_id))
    dimension = len(complex_value.space.axes)
    monomial_count = comb(dimension + degree, degree)
    width = len(cells) * monomial_count
    if width > 4096:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_width",
            message="spline coefficient axis exceeds the admitted envelope",
        )
    interface_count = sum(
        1
        for face in complex_value.faces
        if len(face.maximal_cell_ids) == 2
        and face.dimension == dimension - 1
        and smoothness >= 0
    )
    # Each interface contributes at most one dense row per monomial.  Reserve
    # the full row-by-column materialization before SymPy or RationalMatrix
    # allocation; this bounds both the exact constraint output and elimination.
    constraint_cells = interface_count * monomial_count * width
    if constraint_cells > MAX_SPLINE_CONSTRAINT_CELLS:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.spline_constraints",
            message="spline compatibility matrix exceeds the admitted envelope",
        )
    # The unconstrained case has a width-by-width nullspace basis.  Admit the
    # complete exact result (both matrices and all rational components) before
    # SymPy materializes a dense basis.
    result_cells = constraint_cells + width * width
    estimated_digits = result_cells * MAX_SPLINE_SCALAR_DIGITS
    if result_cells > MAX_SPLINE_RESULT_CELLS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_result_cells",
            message="spline exact result has too many matrix cells",
        )
    if estimated_digits > MAX_SPLINE_RESULT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_result_output",
            message="spline exact result exceeds the admitted digit envelope",
        )
    return complex_value, cells, width


def _spline_space_from_data(
    complex_value: PolytopalComplexClosureResult,
    degree: int,
    smoothness: int,
    coefficient_axis: tuple[tuple[str, tuple[int, ...]], ...],
    constraint_rows: tuple[tuple[Fraction, ...], ...],
    width: int,
) -> SplineSpaceResult:
    """Materialize an admitted spline basis from its exact coefficient rows."""
    matrix = _spline_constraint_matrix(constraint_rows, width)
    # Retain the coefficient-axis width even when there are no interface
    # constraints.  ``sp.Matrix([])`` is 0x0 and would silently erase the
    # polynomial coefficient domain; a shaped zero-row matrix has the correct
    # nullspace (the width standard basis vectors).
    smatrix = (
        sp.zeros(0, width)
        if not constraint_rows
        else sp.Matrix(
            [
                [sp.Rational(v.numerator, v.denominator) for v in row]
                for row in constraint_rows
            ]
        )
    )
    rank = int(smatrix.rank())
    basis = smatrix.nullspace() if width else []
    basis_rows = []
    for vector in basis:
        basis_rows.append(
            tuple(
                CanonicalRational.from_fraction(Fraction(int(v.p), int(v.q)))
                for v in vector
            )
        )
    nullity = width - rank
    if len(basis_rows) != nullity:
        raise ArithmeticError("spline nullspace basis dimension mismatch")
    nullspace = RationalMatrix(
        row_count=len(basis_rows), column_count=width, entries=tuple(basis_rows)
    )
    return SplineSpaceResult(
        complex=complex_value,
        degree=degree,
        smoothness=smoothness,
        coefficient_axis=coefficient_axis,
        compatibility_matrix=matrix,
        rank=rank,
        nullity=nullity,
        nullspace_basis=nullspace,
    )


def spline_space(
    complex_value: PolytopalComplexClosureResult, degree: int, smoothness: int
) -> SplineSpaceResult:
    complex_value, coefficient_axis, constraint_rows, width = _spline_constraint_data(
        complex_value, degree, smoothness
    )
    return _spline_space_from_data(
        complex_value, degree, smoothness, coefficient_axis, constraint_rows, width
    )


def _spline_facet_integer_form(ell: Any) -> tuple[int, int, dict[tuple[int, ...], int]]:
    """Return primitive A*x+B with positive A and the original ambient axes."""
    _, integral = ell.clear_denoms(convert=True)
    _, primitive = integral.primitive()
    terms = primitive.terms()
    leading = terms[0][0].index(1)
    a = int(terms[0][1])
    sign = 1 if a > 0 else -1
    return (
        leading,
        abs(a),
        {exponent: sign * int(value) for exponent, value in terms[1:]},
    )


def _spline_linear_powers(
    terms: dict[tuple[int, ...], int],
    dimension: int,
    degree: int,
) -> list[dict[tuple[int, ...], int]]:
    """Cache B**t by linear convolution; every partial coefficient is <= ||B||_1**t."""
    powers = [{(0,) * dimension: 1}]
    for _ in range(degree):
        request_checkpoint("during spline facet power construction")
        result: dict[tuple[int, ...], int] = {}
        for exponent, coefficient in powers[-1].items():
            request_checkpoint("during spline facet power convolution")
            for shift, scalar in terms.items():
                target = tuple(a + b for a, b in zip(exponent, shift, strict=True))
                result[target] = result.get(target, 0) + coefficient * scalar
        powers.append({exponent: value for exponent, value in result.items() if value})
    return powers


def _spline_facet_remainders(
    ell: Any,
    monomials: tuple[tuple[int, ...], ...],
    degree: int,
    smoothness: int,
) -> tuple[dict[tuple[int, ...], Fraction], ...]:
    """Construct the proved Taylor remainders directly, in ambient axis order.

    Cache integer powers of B and A, then each x**m remainder once per facet.
    Different j pieces have disjoint x support, so construction never adds
    rational coefficients. Other monomial factors only shift cached exponents.
    """
    leading, a, terms = _spline_facet_integer_form(ell)
    dimension = len(ell.gens)
    k = smoothness + 1
    if degree < k:
        identities = []
        for monomial in monomials:
            request_checkpoint("during spline identity remainders")
            identities.append({monomial: Fraction(1)})
        return tuple(identities)
    powers = _spline_linear_powers(terms, dimension, degree)
    denominators = [1]
    for _ in range(degree):
        request_checkpoint("during spline facet denominator powers")
        denominators.append(denominators[-1] * a)
    pieces: list[dict[tuple[int, ...], Fraction]] = []
    for m in range(degree + 1):
        request_checkpoint("during spline facet Taylor pieces")
        piece: dict[tuple[int, ...], Fraction] = {}
        if m < k:
            exponent = tuple(m if i == leading else 0 for i in range(dimension))
            piece[exponent] = Fraction(1)
        else:
            for j in range(k):
                scalar = (-1) ** (m + k - 1) * comb(m, j) * comb(m - j - 1, k - j - 1)
                for exponent, coefficient in powers[m - j].items():
                    request_checkpoint("during spline facet Taylor coefficients")
                    target = tuple(
                        j if i == leading else e for i, e in enumerate(exponent)
                    )
                    piece[target] = Fraction(scalar * coefficient, denominators[m - j])
        pieces.append(piece)
    remainders = []
    for monomial in monomials:
        request_checkpoint("during spline monomial remainder shifts")
        remainder = {}
        for exponent, piece_coefficient in pieces[monomial[leading]].items():
            request_checkpoint("during spline remainder coefficient shifts")
            target = tuple(
                e if i == leading else e + monomial[i] for i, e in enumerate(exponent)
            )
            remainder[target] = piece_coefficient
        remainders.append(remainder)
    return tuple(remainders)


def _spline_constraint_data(
    complex_value: PolytopalComplexClosureResult,
    degree: int,
    smoothness: int,
    *,
    dimension_only: bool = False,
) -> tuple[
    PolytopalComplexClosureResult,
    tuple[tuple[str, tuple[int, ...]], ...],
    tuple[tuple[Fraction, ...], ...],
    int,
]:
    """Build the admitted exact spline matrix once for basis and dimension paths."""
    if dimension_only:
        complex_value, width, _, _ = _admit_spline_dimension(
            complex_value, degree, smoothness
        )
        cells = tuple(
            sorted(complex_value.maximal_cells, key=lambda cell: cell.cell_id)
        )
    else:
        complex_value, cells, width = _admit_spline(complex_value, degree, smoothness)
    dimension = len(complex_value.space.axes)
    monomials = _monomials(dimension, degree)
    coefficient_axis = tuple(
        (cell.cell_id, monomial) for cell in cells for monomial in monomials
    )
    if len(coefficient_axis) != width:
        raise ArithmeticError("spline coefficient-axis admission mismatch")
    symbols = tuple(sp.Symbol(axis) for axis in complex_value.space.axes)
    constraint_rows: list[list[Fraction]] = []
    cell_index = {cell.cell_id: i for i, cell in enumerate(cells)}
    for face in complex_value.faces:
        request_checkpoint("during spline facet assembly")
        supports = tuple(sorted(face.maximal_cell_ids))
        if len(supports) != 2 or face.dimension != dimension - 1 or smoothness < 0:
            continue
        ell = _linear_form(face, symbols)
        facet_remainders = _spline_facet_remainders(ell, monomials, degree, smoothness)
        support_coeffs = set().union(
            *(remainder.keys() for remainder in facet_remainders)
        )
        for exponent in sorted(support_coeffs, reverse=True):
            request_checkpoint("during spline compatibility matrix assembly")
            row = [Fraction(0) for _ in range(width)]
            for index, remainder in enumerate(facet_remainders):
                coefficient = remainder.get(exponent)
                if coefficient:
                    row[cell_index[supports[0]] * len(monomials) + index] = coefficient
                    row[cell_index[supports[1]] * len(monomials) + index] = -coefficient
            if any(row):
                constraint_rows.append(row)
        del facet_remainders, support_coeffs, remainder
    upper_rows = sum(
        1
        for face in complex_value.faces
        if len(face.maximal_cell_ids) == 2
        and face.dimension == dimension - 1
        and smoothness >= 0
    ) * _facet_remainder_dimension(dimension, degree, smoothness)
    if len(constraint_rows) > upper_rows:
        raise ArithmeticError("spline constraint row admission mismatch")
    return (
        complex_value,
        coefficient_axis,
        tuple(tuple(row) for row in constraint_rows),
        width,
    )


def _spline_constraint_matrix(
    rows: tuple[tuple[Fraction, ...], ...], width: int
) -> RationalMatrix:
    entries = []
    for row in rows:
        request_checkpoint("during spline canonical matrix construction")
        entries.append(tuple(CanonicalRational.from_fraction(value) for value in row))
    return RationalMatrix(
        row_count=len(rows), column_count=width, entries=tuple(entries)
    )


def _facet_remainder_bounds(
    ell: Any, degree: int, smoothness: int
) -> tuple[int, tuple[tuple[int, int], ...], int]:
    """Bound numerator and a common denominator by leading-variable exponent.

    Clear denominators and primitive content: ell is a scalar multiple of
    A*x + B(y), with x its lexicographic leading variable. Put k = r+1.
    For m < k the remainder of x**m is x**m. Otherwise Taylor expansion at
    x = -B/A gives, for 0 <= j < k, the coefficient of x**j as

      (-1)**(m+k-1) * binom(m,j) * binom(m-j-1,k-j-1) * (B/A)**(m-j).

    Only the magnitude matters here. The alternating partial binomial sum
    gives the second binomial factor. Every coefficient of B**t is bounded
    by ||B||_1**t, so A**m clears *all* denominators, and the maximum below
    bounds every resulting integer coefficient. Other monomial factors only
    shift exponents. This bounds every total degree <= degree without any
    polynomial powers or divisions. Scalar rescaling of ell changes nothing.
    """
    leading, a, terms = _spline_facet_integer_form(ell)
    b = sum(abs(value) for value in terms.values())
    k = smoothness + 1
    bounds = []
    expansion_digits = 1
    for m in range(degree + 1):
        request_checkpoint("during spline source coefficient bounds")
        if m < k or not b:
            bounds.append((1, 1))
        else:
            numerator = max(
                comb(m, j) * comb(m - j - 1, k - j - 1) * a**j * b ** (m - j)
                for j in range(k)
            )
            bounds.append((numerator, a**m))
        if m >= k:
            # Executed integer convolutions have l1 norm <= b**m. Taylor
            # pieces multiply a coefficient of B**(m-j) by the binomial
            # scalar, then construct Fraction(numerator, a**(m-j)). There
            # are no rational sums, polynomial division, or divisor powers.
            expansion_digits = max(
                expansion_digits,
                decimal_digit_width(a**m),
                decimal_digit_width(b**m),
                *(
                    decimal_digit_width(
                        comb(m, j) * comb(m - j - 1, k - j - 1) * b ** (m - j)
                    )
                    for j in range(k)
                ),
            )
    return leading, tuple(bounds), expansion_digits


def _spline_dimension_storage_bound(
    dimension: int,
    degree: int,
    smoothness: int,
    rows: int,
    width: int,
    output_digits: int,
    column_digits: list[int],
    denominator_digits: list[int],
    expansion_digits: int,
    minor_digits: int,
    intermediate_digits: int,
) -> int:
    """Account live spline payloads, not a process-RSS or allocator guarantee.

    Model: one byte per decimal digit; 64 bytes per integer including its
    header/reference; 64 per Fraction wrapper; 512 per canonical scalar
    wrapper; 8 per container reference; 64 per row/container header. Charge
    all matrix representations simultaneously, even where lifetimes do not
    overlap. Cache terms add 128 bytes for mapping/exponent containers and
    32 per ambient exponent. Reserve 32 maximum-height integer scratch slots.
    Source-complex storage remains owned by complex admission.
    """
    cells = rows * width
    rational = cells * (64 + 2 * 64 + 8) + output_digits
    canonical = cells * (512 + 2 * 64 + 8) + output_digits
    # The Python integer construction list, FLINT input, and separate LU.
    construction = cells * (64 + 8) + rows * sum(column_digits)
    flint_input = cells * 64 + rows * sum(column_digits)
    flint_lu = cells * (64 + minor_digits)
    containers = 4 * (64 * rows + 8 * cells)
    containers += width * (128 + 32 * dimension)  # retained coefficient axis
    column_state = sum(64 + 8 + max(1, digits) for digits in denominator_digits)
    column_state += 4 * width * (64 + 8 + 16)  # admission arrays
    column_state += rows * (64 + 16)  # Python and C permutations
    cache = 0
    if smoothness >= 0:
        k = smoothness + 1
        monomials = comb(dimension + degree, degree)
        facet_rows = _facet_remainder_dimension(dimension, degree, smoothness)
        power_terms = 0
        piece_terms = 0
        if degree >= k:
            power_terms = comb(dimension + degree, degree)
            power_terms += comb(
                dimension - 1 + degree, degree
            )  # convolution accumulator
            for m in range(degree + 1):
                request_checkpoint("during spline cache storage admission")
                piece_terms += (
                    1
                    if m < k
                    else sum(comb(dimension - 1 + m - j, m - j) for j in range(k))
                )
        cache_terms = facet_rows * monomials + power_terms + piece_terms
        # output_digits bounds all shifted remainder coefficients as well:
        # each appears in both signed cell blocks of the rational matrix.
        cache = cache_terms * (128 + 32 * dimension + 64 + 2 * 64 + 8)
        cache += output_digits + 2 * expansion_digits * (power_terms + piece_terms)
        cache += (degree + 1) * (64 + expansion_digits)  # cached A powers
        cache += facet_rows * 128  # support set and sorted exponent references
    source_bounds = (degree + 1) * (128 + 2 * intermediate_digits)
    source_bounds += (dimension + 1) * (64 + intermediate_digits)
    scratch = 32 * (64 + intermediate_digits)
    return (
        rational
        + canonical
        + construction
        + flint_input
        + flint_lu
        + containers
        + column_state
        + cache
        + source_bounds
        + scratch
    )


def _admit_spline_dimension_height(
    complex_value: PolytopalComplexClosureResult,
    degree: int,
    smoothness: int,
    width: int,
    row_bound: int,
) -> tuple[int, int, int]:
    """Admit expansion, stored rationals, and column-cleared integer rank.

    For each column, multiply its incident-facet denominator bounds to get D.
    The actual column LCD divides D. If N_f / D_f bounds a facet entry,
    D * max_f(N_f / D_f) bounds the cleared column's integers. Decimal
    upper bounds are accumulated without forming those products.

    An h-minor is a sum of h! products of h entries in distinct columns.
    Sum the largest h column heights, rather than charging every pivot the
    widest entry. Fraction-free elimination stores minors; its pre-division
    products/differences need at most twice that height plus one digit.
    Column scaling preserves rank and leaves the returned rational matrix
    unchanged. Unit entries stay cheap only if the whole global column has
    denominator one; otherwise its clearing factor scales those units too.
    """
    if not row_bound:
        return 1, 0, 0
    dimension = len(complex_value.space.axes)
    symbols = tuple(sp.Symbol(axis) for axis in complex_value.space.axes)
    monomials = _monomials(dimension, degree)
    cell_index = {
        cell.cell_id: i
        for i, cell in enumerate(
            sorted(complex_value.maximal_cells, key=lambda cell: cell.cell_id)
        )
    }
    denominator_digits = [0] * width
    magnitude_digits = [0] * width
    output_digits = 2 * row_bound * width
    expansion_digits = 1
    facet_rows = _facet_remainder_dimension(dimension, degree, smoothness)
    for face in complex_value.faces:
        request_checkpoint("during spline source facet admission")
        if (
            len(face.maximal_cell_ids) != 2
            or face.dimension != dimension - 1
            or smoothness < 0
            or degree <= smoothness
        ):
            continue
        leading, bounds, facet_expansion_digits = _facet_remainder_bounds(
            _linear_form(face, symbols), degree, smoothness
        )
        expansion_digits = max(expansion_digits, facet_expansion_digits)
        for cell_id in face.maximal_cell_ids:
            offset = cell_index[cell_id] * len(monomials)
            for index, monomial in enumerate(monomials):
                request_checkpoint("during spline global column admission")
                numerator, denominator = bounds[monomial[leading]]
                n_digits = _scaled_component_width(numerator)
                d_digits = _scaled_component_width(denominator)
                column = offset + index
                denominator_digits[column] += d_digits
                magnitude_digits[column] = max(
                    magnitude_digits[column],
                    n_digits - (decimal_digit_width(denominator) - 1),
                )
                entry_digits = max(1, n_digits, d_digits)
                expansion_digits = max(expansion_digits, entry_digits)
                output_digits += 2 * facet_rows * (entry_digits - 1)
    column_digits = [
        max(1, denominator + magnitude)
        for denominator, magnitude in zip(
            denominator_digits, magnitude_digits, strict=True
        )
    ]
    pivots = min(row_bound, width)
    minor_digits = sum(
        sorted(column_digits, reverse=True)[:pivots]
    ) + decimal_digit_width(factorial(pivots))
    intermediate_digits = max(expansion_digits, 2 * minor_digits + 1)
    intermediate_bytes = _spline_dimension_storage_bound(
        dimension,
        degree,
        smoothness,
        row_bound,
        width,
        output_digits,
        column_digits,
        denominator_digits,
        expansion_digits,
        minor_digits,
        intermediate_digits,
    )
    if (
        intermediate_digits > MAX_SPLINE_DIMENSION_INTERMEDIATE_DIGITS
        or intermediate_bytes > MAX_SPLINE_DIMENSION_INTERMEDIATE_BYTES
    ):
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_dimension_height",
            message="spline dimension rank intermediates exceed their height or storage envelope",
        )
    if output_digits > MAX_SPLINE_DIMENSION_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_dimension_output",
            message="spline dimension exact matrix exceeds its output envelope",
        )
    return intermediate_digits, intermediate_bytes, output_digits


def _admit_spline_dimension(
    complex_value: PolytopalComplexClosureResult,
    degree: int,
    smoothness: int,
) -> tuple[PolytopalComplexClosureResult, int, int, int]:
    """Preflight compact matrix construction and exact rank work."""
    complex_value = _admit_complex(complex_value)
    if type(degree) is not int or type(smoothness) is not int:
        _reject("spline_type", "spline degree and smoothness must be exact integers")
    if degree < 0 or degree > 12 or smoothness < -1 or smoothness > 4:
        _reject(
            "spline_parameters", "degree must be in [0, 12] and smoothness in [-1, 4]"
        )
    dimension = len(complex_value.space.axes)
    if any(not axis.strip() for axis in complex_value.space.axes):
        _reject("spline_axes", "complex coordinate axes must be nonempty symbols")
    monomial_count = comb(dimension + degree, degree)
    width = len(complex_value.maximal_cells) * monomial_count
    if width > 4096:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_width",
            message="spline coefficient axis exceeds the admitted envelope",
        )
    interfaces = sum(
        len(face.maximal_cell_ids) == 2
        and face.dimension == dimension - 1
        and smoothness >= 0
        for face in complex_value.faces
    )
    row_bound = interfaces * _facet_remainder_dimension(dimension, degree, smoothness)
    matrix_cells = row_bound * width
    rank_work = 2 * row_bound * width * min(row_bound, width)
    if matrix_cells > MAX_SPLINE_DIMENSION_CONSTRAINT_CELLS:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.spline_dimension_matrix",
            message="spline dimension compatibility matrix exceeds its cell envelope",
        )
    if rank_work > MAX_SPLINE_DIMENSION_RANK_WORK:
        raise OperationResourceAdmissionError(
            location=("complex",),
            code="polytopal_complex.spline_dimension_work",
            message="spline dimension exact rank exceeds its admitted work envelope",
        )
    _admit_spline_dimension_height(complex_value, degree, smoothness, width, row_bound)
    return complex_value, width, row_bound, rank_work


def spline_dimension(request: SplineDimensionRequest) -> SplineDimensionResult:
    """Return the exact spline dimension without constructing a nullspace basis."""
    request = _admit_request(
        request,
        SplineDimensionRequest,
        "spline_dimension_type",
        "expected a canonical spline dimension request",
    )
    # Source admission precedes every polynomial power, remainder, and rank.
    complex_value, axis, rows, width = _spline_constraint_data(
        request.complex,
        request.degree,
        request.smoothness,
        dimension_only=True,
    )
    dimension = len(complex_value.space.axes)
    row_bound = sum(
        len(face.maximal_cell_ids) == 2
        and face.dimension == dimension - 1
        and request.smoothness >= 0
        for face in complex_value.faces
    ) * _facet_remainder_dimension(dimension, request.degree, request.smoothness)
    if len(rows) > row_bound or any(len(row) != width for row in rows):
        raise ArithmeticError("spline dimension matrix shape admission mismatch")
    matrix = _spline_constraint_matrix(rows, width)
    if rows:
        from flint import fmpz_mat

        # Source admission bounds the common denominator of each column.
        # Only globally denominator-one columns leave unit entries unscaled.
        denominators = []
        for column in range(width):
            request_checkpoint("during spline rank column clearing")
            denominators.append(lcm(*(row[column].denominator for row in rows)))
        integers = []
        for row in rows:
            request_checkpoint("during spline integer matrix construction")
            integers.append(
                [
                    value.numerator * (denominators[column] // value.denominator)
                    for column, value in enumerate(row)
                ]
            )
        backend = fmpz_mat(integers)
        del integers
        request_checkpoint("before spline fraction-free elimination")
        # Use FLINT's fraction-free elimination explicitly: its stored minors
        # and two-product updates are exactly the source-admitted envelope.
        # Generic rank() may select an RREF algorithm with extra allocations.
        _, _, _, backend_rank = backend._fflu()
        rank = int(backend_rank)
        request_checkpoint("after spline fraction-free elimination")
    else:
        rank = 0
    nullity = width - rank
    return SplineDimensionResult(
        complex=complex_value,
        degree=request.degree,
        smoothness=request.smoothness,
        coefficient_axis=axis,
        compatibility_matrix=matrix,
        rank=rank,
        nullity=nullity,
    )


def _canonical_spline_evaluation_inputs(
    request: SplineEvaluationRequest,
) -> tuple[ComplexPoint, tuple[CanonicalRational, ...]]:
    point = request.point
    try:
        point = ComplexPoint.model_validate(point.model_dump(mode="python"))
    except Exception:
        _reject("point_shape", "evaluation point must be a canonical complex point")
    if (
        not isinstance(request.basis_coefficients, tuple)
        or len(request.basis_coefficients) > 4096
        or any(
            not isinstance(value, CanonicalRational)
            or value.num.bit_length() > 4 * MAX_CANONICAL_RATIONAL_DIGITS
            or value.den.bit_length() > 4 * MAX_CANONICAL_RATIONAL_DIGITS
            for value in request.basis_coefficients
        )
    ):
        _reject(
            "spline_basis_coordinates",
            "basis coefficients must be a bounded canonical rational tuple",
        )
    try:
        basis_coefficients = tuple(
            CanonicalRational.model_validate(value.model_dump(mode="python"))
            for value in request.basis_coefficients
        )
    except Exception:
        _reject(
            "spline_basis_coordinates",
            "basis coefficients must be a bounded canonical rational tuple",
        )
    return point, basis_coefficients


def _decimal_digits_upper(value: int) -> int:
    if value == 0:
        return 1
    # log10(2) < 30103/100000. Shared admission must not allocate decimal
    # strings for every coefficient before the aggregate bound is known.
    return (abs(value).bit_length() * 30_103) // 100_000 + 1


def _scaled_component_width(value: int) -> int:
    """Return the decimal width one factor adds to an exact product.

    A unit factor is exact and contributes nothing to a product, so charging
    its single digit rejected products whose reduced result stays exactly
    inside the canonical envelope.
    """

    magnitude = abs(value)
    if magnitude == 1:
        return 0
    return decimal_digit_width(magnitude)


def _scalar_product_component_width(left: int, right: int) -> int:
    """Admit a nonzero reduced component without forming an oversized product.

    Two nonunit factors have either d1+d2-1 or d1+d2 decimal digits.
    Only when that interval straddles the cap is an exact threshold comparison
    needed. Dividing the largest allowed component by one factor decides
    admission without allocating the product. Unit factors add no width.
    """
    upper = max(1, _scaled_component_width(left) + _scaled_component_width(right))
    limit = MAX_CANONICAL_RATIONAL_DIGITS
    if upper <= limit or upper - 1 > limit:
        return upper
    if abs(left) <= (10**limit - 1) // abs(right):
        return limit
    return upper


def _cancelled_component_widths(
    numerator_factors: list[int], denominator_factors: list[int]
) -> tuple[int, int] | None:
    """Return reduced-product width bounds, or omit an identically zero term.

    Exact factors cross-cancel before the product is formed, so a coefficient
    of ``1/N`` against a basis entry of ``N`` is exactly ``1`` and a unit basis
    entry widens nothing. Cancelling the factors pairwise bounds the reduced
    product without ever materializing it.
    """

    if 0 in numerator_factors:
        return None
    numerators = numerator_factors.copy()
    denominators = denominator_factors.copy()
    for index, numerator in enumerate(numerators):
        for other, denominator in enumerate(denominators):
            common = gcd(abs(numerator), denominator)
            if common > 1:
                numerator //= common
                numerators[index] = numerator
                denominators[other] = denominator // common
    return (
        sum(_scaled_component_width(value) for value in numerators),
        sum(_scaled_component_width(value) for value in denominators),
    )


def _containing_cell_ids(
    complex_value: PolytopalComplexClosureResult, point: ComplexPoint
) -> frozenset[str]:
    coordinates = tuple(value.as_fraction() for value in point.coordinates)
    return frozenset(
        cell.cell_id
        for cell in complex_value.maximal_cells
        if _contains(cell, coordinates)
    )


def _admit_spline_evaluation_growth(
    spline: SplineSpaceResult,
    coefficients: tuple[CanonicalRational, ...],
    point: ComplexPoint,
    containing_ids: frozenset[str],
) -> None:
    """Bound the full rational sum before constructing its products.

    Each summand is a product of exact rational factors, so its own numerator
    and denominator cross-cancel before they ever meet the sum. A sum of
    ``k`` reduced fractions over a common denominator bounded by the sum of
    their denominator widths has a numerator bounded by the widest term's
    numerator measured against that common denominator, plus the digits needed
    to add ``k`` numerators. Charging each factor's width unreduced, and
    charging a coefficient's denominator to the numerator, refused sums whose
    exact result was inside the envelope.
    """

    term_bounds: list[tuple[int, int]] = []
    for basis_index, scalar in enumerate(coefficients):
        if not scalar.num:
            continue
        for column, (cell_id, exponents) in enumerate(spline.coefficient_axis):
            if cell_id not in containing_ids:
                continue
            basis_scalar = spline.nullspace_basis.entries[basis_index][column]
            if not basis_scalar.num:
                continue
            numerator_factors = [scalar.num, basis_scalar.num]
            denominator_factors = [scalar.den, basis_scalar.den]
            for coordinate, power in zip(point.coordinates, exponents, strict=True):
                numerator_factors.extend([coordinate.num] * power)
                denominator_factors.extend([coordinate.den] * power)
            bound = _cancelled_component_widths(numerator_factors, denominator_factors)
            if bound is not None:
                term_bounds.append(bound)
    if not term_bounds:
        return
    denominator_digits = sum(bound[1] for bound in term_bounds)
    # A single summand is the whole sum, and the least common denominator of
    # one denominator is that denominator, so it needs neither the carry for
    # adding several numerators nor the extra digit the multi-term form allows.
    term_count = len(term_bounds)
    carry = 0 if term_count == 1 else len(str(term_count - 1)) + 1
    numerator_digits = (
        max(
            numerator + denominator_digits - denominator
            for numerator, denominator in term_bounds
        )
        + carry
    )
    if max(numerator_digits, denominator_digits) > MAX_CANONICAL_RATIONAL_DIGITS:
        raise OperationResourceAdmissionError(
            location=("basis_coefficients",),
            code="polytopal_complex.spline_evaluation_growth",
            message="spline evaluation exceeds the canonical rational output envelope",
        )


def _evaluate_spline_basis_combination(
    spline: SplineSpaceResult,
    coefficients: tuple[CanonicalRational, ...],
    point: ComplexPoint,
    containing_ids: frozenset[str],
) -> tuple[tuple[str, ...], Fraction | None]:
    cells = tuple(
        cell for cell in spline.complex.maximal_cells if cell.cell_id in containing_ids
    )
    point_fractions = tuple(value.as_fraction() for value in point.coordinates)
    if not cells:
        return (), None
    coefficient_fractions = tuple(value.as_fraction() for value in coefficients)
    basis_values = tuple(
        tuple(value.as_fraction() for value in row)
        for row in spline.nullspace_basis.entries
    )
    combined = [Fraction(0) for _ in spline.coefficient_axis]
    for basis_index, scalar in enumerate(coefficient_fractions):
        if not scalar:
            continue
        for column, entry in enumerate(basis_values[basis_index]):
            if entry:
                combined[column] += scalar * entry
    by_cell: dict[str, list[Fraction]] = {cell.cell_id: [] for cell in cells}
    for coefficient, (cell_id, exponents) in zip(
        combined, spline.coefficient_axis, strict=True
    ):
        if cell_id not in by_cell or not coefficient:
            continue
        monomial = Fraction(1)
        for coordinate, power in zip(point_fractions, exponents, strict=True):
            monomial *= coordinate**power
        by_cell[cell_id].append(coefficient * monomial)
    values = tuple(sum(terms, Fraction(0)) for terms in by_cell.values())
    if any(other != values[0] for other in values[1:]):
        raise ArithmeticError("canonical spline basis disagrees on a shared face")
    return tuple(cell.cell_id for cell in cells), values[0]


def spline_evaluate(
    request: SplineEvaluationRequest,
) -> SplineEvaluationResult:
    """Evaluate a linear combination of the canonical spline-space basis.

    The request carries the complex and spline parameters rather than a
    caller-constructed basis, so the coefficient coordinates are interpreted
    against the exact nullspace produced by this operation.  Admission and
    basis construction are the same bounded path used by ``spline_space``.
    """

    request = _admit_request(
        request,
        SplineEvaluationRequest,
        "spline_evaluation_type",
        "expected a canonical spline evaluation request",
    )
    point, basis_coefficients = _canonical_spline_evaluation_inputs(request)
    spline = spline_space(request.complex, request.degree, request.smoothness)
    if len(basis_coefficients) != spline.nullity:
        _reject(
            "spline_basis_coordinates",
            "basis_coefficients must have one entry per canonical spline basis row",
        )
    axes = tuple(spline.complex.space.axes)
    if len(point.coordinates) != len(axes):
        _reject("point_axis", "evaluation point must use the complex coordinate axes")
    containing_ids = _containing_cell_ids(spline.complex, point)
    if containing_ids:
        _admit_spline_evaluation_growth(
            spline, basis_coefficients, point, containing_ids
        )
    cell_ids, value = _evaluate_spline_basis_combination(
        spline, basis_coefficients, point, containing_ids
    )
    return SplineEvaluationResult(
        complex=spline.complex,
        degree=spline.degree,
        smoothness=spline.smoothness,
        basis_coefficients=basis_coefficients,
        point=point,
        containing_cell_ids=cell_ids,
        value=None if value is None else CanonicalRational.from_fraction(value),
    )


__all__ = [
    "piecewise_polynomial_add",
    "piecewise_polynomial_evaluate",
    "piecewise_polynomial_from_maximal_pieces",
    "piecewise_polynomial_multiply",
    "spline_evaluate",
    "spline_space",
]


def _spline_dimension_output_digit_bound(
    rows: tuple[tuple[Fraction, ...], ...],
    width: int,
    max_entry_digits: int,
) -> int:
    """Bound the stored rational height of the exact compatibility matrix.

    The complex and coefficient axis are fixed-cardinality structural data
    already admitted by the input and width envelopes; the matrix is the only
    component that can grow, and every stored cell is a reduced rational with
    numerator and denominator within the measured entry-height bound.
    """
    return len(rows) * width * 2 * max_entry_digits


def _admit_spline_rank_matrix(
    rows: tuple[tuple[Fraction, ...], ...], width: int
) -> None:
    """Admit exact matrix height and rank intermediates before elimination."""
    if any(len(row) != width for row in rows):
        raise ArithmeticError("spline rank matrix shape admission mismatch")
    max_entry_digits = max(
        (
            max(
                decimal_digit_width(value.numerator),
                decimal_digit_width(value.denominator),
            )
            for row in rows
            for value in row
        ),
        default=1,
    )
    output_digits = _spline_dimension_output_digit_bound(rows, width, max_entry_digits)
    if output_digits > MAX_SPLINE_DIMENSION_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_dimension_output",
            message="spline dimension exact matrix exceeds its output envelope",
        )
    pivot_size = min(len(rows), width)
    intermediate_digits = (pivot_size + 1) * (
        max_entry_digits + len(str(max(len(rows), width))) + 2
    )
    intermediate_bytes = len(rows) * width * (2 * intermediate_digits + 16)
    if (
        intermediate_digits > MAX_SPLINE_DIMENSION_INTERMEDIATE_DIGITS
        or intermediate_bytes > MAX_SPLINE_DIMENSION_INTERMEDIATE_BYTES
    ):
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_dimension_height",
            message="spline dimension rank intermediates exceed their height or storage envelope",
        )


def _spline_nullspace_scalar_digit_bound(
    constraint_rows: tuple[tuple[Fraction, ...], ...], width: int
) -> int:
    """Bound exact nullspace coefficient height from admitted matrix minors."""
    maximum_entry_digits = max(
        (
            _decimal_digits_upper(value.numerator)
            + _decimal_digits_upper(value.denominator)
            for row in constraint_rows
            for value in row
        ),
        default=1,
    )
    rank_bound = min(len(constraint_rows), width)
    row_height = (width + 1) * maximum_entry_digits + len(str(width + 1))
    determinant_digits = rank_bound * row_height + rank_bound * len(
        str(max(rank_bound, 1))
    )
    if determinant_digits > MAX_CANONICAL_RATIONAL_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_coordinates_height",
            message="the canonical spline basis may exceed the exact rational component bound",
        )
    return max(1, 2 * determinant_digits + 4)


def _spline_basis_coordinates(
    space: SplineSpaceResult, vector: tuple[Fraction, ...]
) -> tuple[Fraction, ...]:
    """Recover exact coordinates from the unit columns of a nullspace basis."""
    basis = tuple(
        tuple(value.as_fraction() for value in row)
        for row in space.nullspace_basis.entries
    )
    free_columns: list[int | None] = [None] * len(basis)
    for column in range(len(space.coefficient_axis)):
        one_rows = [row for row, values in enumerate(basis) if values[column] == 1]
        if len(one_rows) == 1 and all(
            value == 0 or row == one_rows[0]
            for row, values in enumerate(basis)
            for value in (values[column],)
        ):
            row_index = one_rows[0]
            if free_columns[row_index] is None:
                free_columns[row_index] = column
    if any(column is None for column in free_columns):
        raise ArithmeticError(
            "canonical spline nullspace lost its free-coordinate axes"
        )
    coordinates = tuple(vector[column] for column in free_columns if column is not None)
    reconstructed = tuple(
        sum(
            (coordinates[row] * values[column] for row, values in enumerate(basis)),
            Fraction(0),
        )
        for column in range(len(space.coefficient_axis))
    )
    if reconstructed != vector:
        _reject(
            "spline_coordinates_not_member",
            "piece polynomials are not in the exact span of the retained spline basis",
        )
    return coordinates


def _admit_spline_coordinate_materialization(
    complex_value: PolytopalComplexClosureResult,
    coefficient_axis: tuple[tuple[str, tuple[int, ...]], ...],
    constraint_rows: tuple[tuple[Fraction, ...], ...],
    vector: tuple[Fraction, ...],
    width: int,
) -> None:
    """Bound retained basis bytes and exact work before nullspace expansion."""
    maximum_entry_digits = max(
        (
            _decimal_digits_upper(value.numerator)
            + _decimal_digits_upper(value.denominator)
            for row in constraint_rows
            for value in row
        ),
        default=1,
    )
    rank_bound = min(len(constraint_rows), width)
    row_height = (width + 1) * maximum_entry_digits + len(str(width + 1))
    determinant_digits = rank_bound * row_height + rank_bound * len(
        str(max(rank_bound, 1))
    )
    if determinant_digits > MAX_CANONICAL_RATIONAL_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_coordinates_height",
            message="the canonical spline basis may exceed the exact rational component bound",
        )
    # With no interface constraints the nullspace is the full standard basis,
    # so the recovered coordinates are exactly the source components and no
    # basis growth is incurred.  Charging the worst-case determinant width
    # there would reject representable constants (for example a one-cell
    # degree-zero space, whose basis is ``[1]``).
    basis_scalar_digits = (
        1 if not constraint_rows else max(1, 2 * determinant_digits + 4)
    )
    coordinate_scalar_digits = max(
        (
            _decimal_digits_upper(value.numerator)
            + _decimal_digits_upper(value.denominator)
            for value in vector
        ),
        default=1,
    )
    result_bound = (
        (len(constraint_rows) * width + width * width) * (2 * basis_scalar_digits + 32)
        + width * (coordinate_scalar_digits + 32)
        + 512 * len(coefficient_axis)
        + 4096
    )
    if result_bound > MAX_SPLINE_COORDINATE_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_coordinates_output",
            message="the source-bound spline space and coordinates exceed the output envelope",
        )
    matrix_work = len(constraint_rows) * width
    if matrix_work + 3 * width * width > 32_000_000:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_coordinates_work",
            message="spline membership and basis-coordinate work exceed the admitted envelope",
        )
    # With no nonzero constraints the canonical nullspace is the identity.
    # Coordinates are retained source components, and reconstruction only
    # copies them: neither rational products nor sums can grow. The matrix
    # work and output bounds above still apply, including for wide identities.
    if not any(any(row) for row in constraint_rows):
        return
    reconstruction_digits = width * (
        coordinate_scalar_digits + basis_scalar_digits + len(str(width)) + 2
    )
    if reconstruction_digits > MAX_CANONICAL_RATIONAL_DIGITS:
        raise OperationResourceAdmissionError(
            location=("function",),
            code="polytopal_complex.spline_coordinates_reconstruction_height",
            message="reconstructing the basis coordinates may exceed the exact scalar envelope",
        )
    coefficient_digits = coordinate_scalar_digits
    for row in constraint_rows:
        value_digits = max(
            (
                _decimal_digits_upper(value.numerator)
                + _decimal_digits_upper(value.denominator)
                for value in row
            ),
            default=1,
        )
        if (
            width * (value_digits + coefficient_digits + len(str(width)) + 2)
            > MAX_CANONICAL_RATIONAL_DIGITS
        ):
            raise OperationResourceAdmissionError(
                location=("function",),
                code="polytopal_complex.spline_coordinates_height",
                message="spline membership products exceed the exact scalar envelope",
            )


def spline_coordinates(
    request: SplineCoordinatesRequest,
) -> SplineCoordinatesResult:
    """Express one supplied piecewise polynomial in the canonical spline basis.

    The operation ignores caller-provided compatibility claims and derives the
    exact cell coefficient vector from the source pieces.  Membership is
    established by the retained spline compatibility matrix, then coordinates
    are recovered from the unit columns of the canonical nullspace basis.
    """
    if not isinstance(request, SplineCoordinatesRequest):
        _reject(
            "spline_coordinates_type", "expected a canonical spline-coordinate request"
        )
    function = request.function
    if not isinstance(function, PiecewisePolynomialResult):
        _reject("spline_coordinates_function", "expected a piecewise-polynomial value")

    complex_value, _, _width = _admit_spline(
        function.complex, request.degree, request.smoothness
    )
    pieces = _canonical_piece_assignments(complex_value, function.pieces)
    cell_order = tuple(
        sorted(complex_value.maximal_cells, key=lambda cell: cell.cell_id)
    )
    monomials = _monomials(len(complex_value.space.axes), request.degree)
    coefficient_axis = tuple(
        (cell.cell_id, monomial) for cell in cell_order for monomial in monomials
    )
    columns = {axis: index for index, axis in enumerate(coefficient_axis)}
    coefficients = [Fraction(0) for _ in coefficient_axis]
    pieces_by_cell = {piece.cell_id: piece.polynomial for piece in pieces}
    variables = tuple(complex_value.space.axes)
    for cell_id in (cell.cell_id for cell in cell_order):
        polynomial = pieces_by_cell[cell_id]
        if polynomial.variables != variables:
            _reject(
                "spline_coordinates_ring", "piece variables must match the complex axes"
            )
        for term in polynomial.polynomial.terms:
            if sum(term.exponents) > request.degree:
                _reject(
                    "spline_coordinates_degree",
                    "every piece degree must be at most the requested spline degree",
                )
            column = columns.get((cell_id, term.exponents))
            if column is None:
                _reject(
                    "spline_coordinates_axis",
                    "a piece term is outside the monomial axis",
                )
            coefficients[column] = term.coefficient.as_fraction()

    complex_value, axis, constraint_rows, width = _spline_constraint_data(
        complex_value, request.degree, request.smoothness
    )
    if axis != coefficient_axis:
        raise ArithmeticError("spline coordinate coefficient-axis mismatch")
    vector = tuple(coefficients)
    _admit_spline_coordinate_materialization(
        complex_value, coefficient_axis, constraint_rows, vector, width
    )
    if any(
        sum(
            (entry * value for entry, value in zip(row, vector, strict=True)),
            Fraction(0),
        )
        for row in constraint_rows
    ):
        _reject(
            "spline_coordinates_not_member",
            "piece polynomials do not satisfy the requested exact C^r interface conditions",
        )

    space = _spline_space_from_data(
        complex_value,
        request.degree,
        request.smoothness,
        coefficient_axis,
        constraint_rows,
        width,
    )
    basis_coordinates = _spline_basis_coordinates(space, vector)
    return SplineCoordinatesResult(
        spline_space=space,
        basis_coordinates=tuple(
            CanonicalRational.from_fraction(value) for value in basis_coordinates
        ),
    )


def spline_refinement_map(
    request: SplineRefinementMapRequest,
) -> SplineRefinementMapResult:
    """Return the exact cellwise coefficient injection from coarse splines.

    Every coarse basis vector is copied to the unique fine cell contained in
    each common-refinement pair.  The copied vectors are checked against the
    exact refined compatibility matrix before the map is returned.
    """
    if not isinstance(request, SplineRefinementMapRequest):
        _reject(
            "spline_refinement_map_type",
            "expected a canonical spline refinement-map request",
        )
    try:
        request_payload = request.model_dump(mode="python")
        request = SplineRefinementMapRequest.model_validate(request_payload)
    except Exception:
        _reject(
            "spline_refinement_map_input",
            "refinement-map fields must be canonical",
        )
    if request_payload != request.model_dump(mode="python"):
        _reject(
            "spline_refinement_map_input",
            "refinement-map fields must be canonical",
        )

    # All public admissions, including the overlay candidate work, happen
    # before any overlay or spline matrix is expanded.
    from jacobian.math.geometry.polytopes.complexes._refinement import (
        _admit as _admit_common_refinement,
    )

    _admit_common_refinement(request.coarse, request.refined)
    coarse_admitted, _coarse_cells, coarse_width = _admit_spline(
        request.coarse, request.degree, request.smoothness
    )
    _refined_admitted, refined_width, refined_row_bound, _ = _admit_spline_dimension(
        request.refined, request.degree, request.smoothness
    )
    map_work = refined_row_bound * refined_width * coarse_width
    if map_work > MAX_SPLINE_REFINEMENT_MAP_WORK:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_refinement_map_work",
            message="exact spline refinement inclusion exceeds its work envelope",
        )
    source_dimension = len(coarse_admitted.space.axes)
    coarse_monomial_count = comb(source_dimension + request.degree, request.degree)
    coarse_interface_count = sum(
        len(face.maximal_cell_ids) == 2
        and face.dimension == source_dimension - 1
        and request.smoothness >= 0
        for face in coarse_admitted.faces
    )
    source_cells_bound = (
        coarse_width * coarse_width
        + coarse_interface_count * coarse_monomial_count * coarse_width
    )
    target_cells_bound = refined_row_bound * refined_width
    if source_cells_bound + target_cells_bound > MAX_SPLINE_REFINEMENT_RESULT_CELLS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_refinement_map_output",
            message="the retained source and target spline matrices exceed the map output envelope",
        )
    coarse_row_bound = coarse_interface_count * _facet_remainder_dimension(
        source_dimension, request.degree, request.smoothness
    )
    source_rank_work_bound = (
        2 * coarse_row_bound * coarse_width * min(coarse_row_bound, coarse_width)
    )
    target_rank_work_bound = (
        2 * refined_width * min(refined_width, refined_row_bound) * refined_row_bound
    )
    if (
        source_rank_work_bound + target_rank_work_bound
        > 2 * MAX_SPLINE_DIMENSION_RANK_WORK
    ):
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_refinement_map_rank_work",
            message="combined exact spline rank work exceeds the refinement-map envelope",
        )
    output_digits_bound = (
        source_cells_bound + target_cells_bound
    ) * MAX_SPLINE_SCALAR_DIGITS + 4096 * (coarse_width + refined_width)
    if output_digits_bound > MAX_SPLINE_REFINEMENT_MAP_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_refinement_map_output",
            message="source, target, and refinement map exceed the composite output envelope",
        )

    from jacobian.math.geometry.polytopes.complexes.operations import (
        polytopal_complex_common_refinement,
    )

    refinement = polytopal_complex_common_refinement(request.coarse, request.refined)
    # A refinement of the coarse complex has one top-dimensional intersection
    # per fine cell, and the overlay must be the supplied refined complex.
    target_geometry = {
        cell.cell_id: tuple(
            sorted(
                tuple(coordinate.as_fraction() for coordinate in vertex.coordinates)
                for vertex in cell.vertices
            )
        )
        for cell in refinement.right.maximal_cells
    }
    overlay_geometry = {
        cell.cell_id: tuple(
            sorted(
                tuple(coordinate.as_fraction() for coordinate in vertex.coordinates)
                for vertex in cell.vertices
            )
        )
        for cell in refinement.refinement.maximal_cells
    }
    pairs_by_target: dict[str, list[Any]] = {}
    for pair in refinement.cell_pairs:
        pairs_by_target.setdefault(pair.right_cell_id, []).append(pair)
    refined_cells = tuple(
        sorted(refinement.right.maximal_cells, key=lambda cell: cell.cell_id)
    )
    target_ids = tuple(cell.cell_id for cell in refined_cells)
    if (
        target_geometry != overlay_geometry
        or set(pairs_by_target) != set(target_ids)
        or any(len(pairs_by_target[cell_id]) != 1 for cell_id in target_ids)
        or any(
            pairs_by_target[cell_id][0].refined_cell_id != cell_id
            for cell_id in target_ids
        )
    ):
        _reject(
            "spline_refinement_map_not_refinement",
            "the supplied target complex must be a face-to-face refinement of the source",
        )
    lineage = tuple(
        SplineCellRefinementLineage(
            coarse_cell_id=pairs_by_target[cell_id][0].left_cell_id,
            refined_cell_id=cell_id,
            common_refinement_cell_id=pairs_by_target[cell_id][0].refined_cell_id,
        )
        for cell_id in target_ids
    )

    # The common-refinement constructors return canonical complexes. Build
    # coefficient data from those exact values so all retained axes and matrix
    # columns use the same canonical cell IDs.
    coarse_complex, coarse_axis, coarse_rows, _ = _spline_constraint_data(
        refinement.left, request.degree, request.smoothness
    )
    _refined_complex, refined_axis, refined_rows, _ = _spline_constraint_data(
        refinement.right, request.degree, request.smoothness, dimension_only=True
    )
    _admit_spline_rank_matrix(coarse_rows, coarse_width)
    _admit_spline_rank_matrix(refined_rows, refined_width)
    basis_scalar_digits = _spline_nullspace_scalar_digit_bound(
        coarse_rows, coarse_width
    )
    basis_digits_bound = output_digits_bound + coarse_width * coarse_width * max(
        0, 2 * basis_scalar_digits + 32 - MAX_SPLINE_SCALAR_DIGITS
    )
    if basis_digits_bound > MAX_SPLINE_REFINEMENT_MAP_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("degree",),
            code="polytopal_complex.spline_refinement_map_output",
            message="the exact source basis and refinement map exceed the output envelope",
        )
    source_space = _spline_space_from_data(
        coarse_complex,
        request.degree,
        request.smoothness,
        coarse_axis,
        coarse_rows,
        coarse_width,
    )
    source_matrix = source_space.compatibility_matrix
    target_matrix = _spline_constraint_matrix(refined_rows, refined_width)

    # Rank work and output digit bounds are checked before exact rank or nullspace
    # materialization.  The per-operation admission above bounds each matrix;
    # this composite bound additionally covers both retained matrices and the
    # coefficient copy used to establish image membership.
    if refined_rows:
        from flint import fmpq, fmpq_mat

        target_backend = fmpq_mat(
            [
                [fmpq(value.numerator, value.denominator) for value in row]
                for row in refined_rows
            ]
        )
        target_rank = int(target_backend.rank())
    else:
        target_rank = 0
    target_nullity = refined_width - target_rank

    # The result retains one source nullspace and one refined compatibility
    # matrix. Admit the encoded exact value before constructing the result.
    source_cell_index = {
        cell.cell_id: position
        for position, cell in enumerate(
            sorted(refinement.left.maximal_cells, key=lambda cell: cell.cell_id)
        )
    }
    monomial_count = len(coarse_axis) // len(source_cell_index)
    target_entries = tuple(
        tuple(value.as_fraction() for value in row) for row in target_matrix.entries
    )
    for basis_row in source_space.nullspace_basis.entries:
        source_values = tuple(value.as_fraction() for value in basis_row)
        transferred = [Fraction(0) for _ in range(refined_width)]
        for refined_index, cell_id in enumerate(target_ids):
            pair = pairs_by_target[cell_id][0]
            source_block = source_cell_index[pair.left_cell_id]
            source_offset = source_block * monomial_count
            target_offset = refined_index * monomial_count
            transferred[target_offset : target_offset + monomial_count] = source_values[
                source_offset : source_offset + monomial_count
            ]
        if any(
            sum(
                (
                    coefficient * value
                    for coefficient, value in zip(row, transferred, strict=True)
                ),
                Fraction(0),
            )
            for row in target_entries
        ):
            raise ArithmeticError(
                "coarse spline basis image violates a refined facet constraint"
            )

    return SplineRefinementMapResult(
        coarse_complex=refinement.left,
        refined_complex=refinement.right,
        degree=request.degree,
        smoothness=request.smoothness,
        coarse_coefficient_axis=coarse_axis,
        coarse_compatibility_matrix=source_matrix,
        coarse_rank=source_space.rank,
        coarse_nullspace_basis=source_space.nullspace_basis,
        refined_coefficient_axis=refined_axis,
        refined_compatibility_matrix=target_matrix,
        refined_rank=target_rank,
        refined_nullity=target_nullity,
        cell_lineage=lineage,
    )
