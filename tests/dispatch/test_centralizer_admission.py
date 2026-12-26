"""Native/public centralizer admission, exact result decoding and composition."""

import json
from fractions import Fraction

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.dispatch import invoke_operation
from jacobian.math.matrices.canonical_forms import centralizer_basis
from jacobian.math.matrices.canonical_forms._models import CentralizerResult
from jacobian.math.matrices.values import RationalMatrix, rational_matrix_from_fractions


def _source(size: int, regime: str, scale: int) -> RationalMatrix:
    def entry(i: int, j: int) -> Fraction:
        if regime == "jordan":
            return Fraction(scale if j == i + 1 else 0)
        return Fraction((i if regime == "diagonal" else scale) if i == j else 0)

    return rational_matrix_from_fractions(
        tuple(tuple(entry(i, j) for j in range(size)) for i in range(size))
    )


@pytest.mark.parametrize(
    ("size", "regime"),
    [(3, "jordan"), (16, "jordan"), (17, "scalar"), (32, "diagonal")],
)
def test_new_centralizer_regimes_roundtrip_and_consume_basis(
    size: int, regime: str
) -> None:
    source = _source(size, regime, 10**255 if regime == "jordan" else 7)
    native = centralizer_basis(source)
    catalog = Catalog.open()
    output = invoke_operation(
        "matrix.centralizer.compute",
        {"matrix": source.model_dump(mode="json")},
        catalog,
    ).output
    restored = CentralizerResult.model_validate_json(json.dumps(output))
    assert restored == native
    assert restored.dimension == (size**2 if regime == "scalar" else size)
    # The producer's exact canonical matrix crosses JSON unchanged into a real
    # matrix consumer, even when the source order exceeds the old order16 cap.
    basis_wire = output["basis"][0]
    consumed = invoke_operation(
        "matrix.rank.compute", {"matrix": basis_wire}, catalog
    ).output
    assert consumed["rank"] == sum(
        value.num != 0 for row in restored.basis[0].entries for value in row
    )


@pytest.mark.parametrize(
    ("size", "regime", "code"),
    [
        (23, "scalar", "matrix.centralizer.output"),
        (17, "jordan", "matrix.centralizer.work"),
        (3, "height", "matrix.centralizer.source_height"),
    ],
)
def test_native_and_dispatch_keep_resource_refusals(
    size: int, regime: str, code: str
) -> None:
    source = _source(size, regime, 10**256 if regime == "height" else 1)
    for run in (
        lambda: centralizer_basis(source),
        lambda: invoke_operation(
            "matrix.centralizer.compute",
            {"matrix": source.model_dump(mode="json")},
            Catalog.open(),
        ),
    ):
        with pytest.raises(OperationResourceAdmissionError) as exc:
            run()
        assert exc.value.errors()[0]["type"] == code
