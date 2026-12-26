"""Required public API for jacobian.math.matrices.combinatorial."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.matrices import combinatorial as combinatorial_matrices


def test_required_public_api_symbols() -> None:
    expected = (
        "HadamardMatrix",
        "SignMatrix",
        "determinant_profile",
        "gram_profile",
        "kronecker",
        "normalize",
        "recognize_hadamard",
        "sign_profile",
        "sylvester",
    )
    assert_public_exports(combinatorial_matrices, expected)
