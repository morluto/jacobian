"""Exact CRT promotion for admitted systems and congruence intersections."""

from __future__ import annotations

from math import gcd
from operator import index

from jacobian._execution import BackendFailureReason, OperationBackendError


def solve_compatible_congruences(
    pairs: tuple[tuple[int, int], ...], combined_modulus: int
) -> tuple[int, int]:
    """Check the backend's canonical solution against an admitted system."""
    try:
        from sympy.ntheory.modular import solve_congruence
    except ImportError as exc:
        raise OperationBackendError(BackendFailureReason.INITIALIZATION) from exc

    try:
        candidate = solve_congruence(*pairs, check=False)
        if type(candidate) is not tuple or len(candidate) != 2:
            raise ValueError("CRT backend returned no canonical pair")
        raw_residue, raw_modulus = candidate
        if isinstance(raw_residue, bool) or isinstance(raw_modulus, bool):
            raise ValueError("CRT backend returned a Boolean")
        residue, modulus = index(raw_residue), index(raw_modulus)
        if modulus != combined_modulus or not 0 <= residue < combined_modulus:
            raise ValueError("CRT backend returned a noncanonical solution")
        if any(residue % m != expected for expected, m in pairs):
            raise ValueError("CRT backend result violates the source congruences")
    except (ArithmeticError, AttributeError, TypeError, ValueError) as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
    return residue, modulus


def intersect_congruences(
    left: tuple[int, int], right: tuple[int, int]
) -> tuple[int, int] | None:
    """Intersect two canonical congruence classes, with None for incompatibility."""
    shared = gcd(left[1], right[1])
    if (left[0] - right[0]) % shared:
        return None
    return solve_compatible_congruences((left, right), left[1] // shared * right[1])
