"""One-shot SymPy kernel for selected-image isolation behind a killable deadline."""

from __future__ import annotations

from fractions import Fraction

from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.canonical import parse_canonical_integer
from jacobian.math.number_theory.number_fields._real_embedding_order_protocol import (
    SelectedImageWorkerComplete,
    SelectedImageWorkerError,
    SelectedImageWorkerRequest,
)
from jacobian.math.number_theory.number_fields._selected_image import (
    IsolationError,
    isolate_selected_image,
)


def compute_selected_image_isolation(
    request: SelectedImageWorkerRequest,
) -> SelectedImageWorkerComplete | SelectedImageWorkerError:
    import sympy

    field = request.field
    alpha = sympy.Symbol("alpha")
    polynomial = sympy.Poly.from_list(
        list(field.coefficients_descending),
        gens=alpha,
        domain=sympy.QQ,
    )
    algebraic_field = sympy.QQ.alg_field_from_poly(
        polynomial,
        alias="alpha",
        root_index=request.real_root_index,
    )

    # In descending degree order, trailing zeros encode powers of the generator.
    value = algebraic_field.new(
        [
            algebraic_field.dom.convert(Fraction(coefficient))
            for coefficient in request.value_coefficients_descending
        ]
    )
    try:
        order, interval = isolate_selected_image(
            algebraic_field,
            value,
            field_degree=field.degree,
            height_bound=parse_canonical_integer(
                request.minimal_polynomial_coefficient_bound
            ),
        )
    except IsolationError as exc:
        return SelectedImageWorkerError(
            kind="error", reason=exc.reason, message=str(exc)
        )
    return SelectedImageWorkerComplete(
        kind="complete", order=order, isolating_interval=interval
    )


def main() -> int:
    request = SelectedImageWorkerRequest.model_validate_json(
        __import__("sys").stdin.buffer.read(),
        strict=True,
    )
    response = compute_selected_image_isolation(request)
    __import__("sys").stdout.buffer.write(
        encode_worker_result_frame(response.model_dump(mode="json"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
