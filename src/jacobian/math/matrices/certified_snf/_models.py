"""Private operation contracts for certified Smith normal form."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import TypeAdapter, WithJsonSchema, model_validator
from pydantic.json_schema import JsonSchemaValue

from jacobian._exact import DecimalIntegerEncoding
from jacobian._models import StrictModel
from jacobian.math.matrices.certified_snf.values import (
    MAX_CERTIFIED_SNF_INPUT_DIGITS,
    MAX_CERTIFIED_SNF_INPUT_DIMENSION,
    SmithNormalFormCertificate,
)
from jacobian.math.matrices.symbolic.values import RationalPolynomialMatrix
from jacobian.math.matrices.values import (
    IntegerMatrix,
    SmithNormalForm,
    integer_matrix_axis_schema,
)


class PolynomialSmithRequest(StrictModel):
    matrix: RationalPolynomialMatrix


def _certified_smith_input_schema() -> JsonSchemaValue:
    """Project the producer's request bounds without creating another value type."""

    schema = integer_matrix_axis_schema(MAX_CERTIFIED_SNF_INPUT_DIMENSION)
    schema["description"] = (
        "A nonempty integer rectangle for certified Smith normal form."
    )
    schema["required"] = ["entries"]
    for axis in ("row_count", "column_count"):
        schema["properties"][axis]["minimum"] = 1
    entries = schema["properties"]["entries"]
    entries.pop("default", None)
    entries["minItems"] = entries["items"]["minItems"] = 1
    entries["items"]["items"] = TypeAdapter(
        Annotated[int, DecimalIntegerEncoding(MAX_CERTIFIED_SNF_INPUT_DIGITS)]
    ).json_schema()
    return schema


class CertifiedSmithNormalFormRequest(StrictModel):
    matrix: Annotated[
        IntegerMatrix,
        WithJsonSchema(_certified_smith_input_schema()),
    ]


class CertifiedSmithNormalFormResult(StrictModel):
    smith_form: SmithNormalForm
    certificate: SmithNormalFormCertificate

    @model_validator(mode="after")
    def require_matching_smith_form(self) -> Self:
        if (
            self.smith_form.normal_form != self.certificate.diagonal
            or self.smith_form.rank != self.certificate.rank
            or self.smith_form.invariant_factors != self.certificate.invariant_factors
        ):
            raise ValueError("the Smith form must agree with its certificate")
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        certificate: SmithNormalFormCertificate,
    ) -> Self:
        """Construct the result emitted by the trusted Smith kernel."""

        return cls.model_construct(
            smith_form=SmithNormalForm.model_construct(
                normal_form=certificate.diagonal,
                rank=certificate.rank,
                invariant_factors=certificate.invariant_factors,
            ),
            certificate=certificate,
        )


__all__ = [
    "CertifiedSmithNormalFormRequest",
    "CertifiedSmithNormalFormResult",
]
