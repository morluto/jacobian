"""Requests for a single rational exposed-face reduction."""

from collections.abc import Callable, Iterable, Mapping, Sized
from dataclasses import dataclass

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.canonical import decimal_digit_width
from jacobian.math.matrices.semidefinite.values import (
    MAX_SEMIDEFINITE_CELLS,
    MAX_SEMIDEFINITE_EQUALITIES,
    RationalSemidefiniteSystem,
)
from jacobian.math.matrices.values import MAX_RATIONAL_MATRIX_AXIS, RationalMatrix

_MAX_SOURCE_DIGITS = 8_000_000


def _cell_error() -> PydanticCustomError:
    return PydanticCustomError(
        "semidefinite.face_cell_envelope",
        "source and reduced matrices exceed the dense cell envelope",
    )


def _equality_error() -> PydanticCustomError:
    return PydanticCustomError(
        "semidefinite.face_equality_envelope",
        f"source equalities exceed the admitted {MAX_SEMIDEFINITE_EQUALITIES}-item envelope",
    )


def _bounded_array(
    value: object,
    limit: int,
    error: Callable[[], PydanticCustomError],
    read_item: Callable[[object], object],
) -> object:
    """Read each child before advancing its parent, including one-shot iterators."""
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        return value
    if isinstance(value, Sized) and len(value) > limit:
        raise error()
    collected = []
    for index, item in enumerate(value):
        if index >= limit:
            raise error()
        collected.append(read_item(item))
    return tuple(collected)


def _component_digits(value: object) -> int:
    if isinstance(value, str):
        return len(value) - value.startswith("-")
    return decimal_digit_width(value) if type(value) is int else 0


@dataclass
class _FaceInputBudget:
    cells: int = MAX_SEMIDEFINITE_CELLS
    rows: int = MAX_SEMIDEFINITE_CELLS
    digits: int = _MAX_SOURCE_DIGITS

    def scalar(self, value: object) -> object:
        if isinstance(value, Mapping):
            parts = (value.get("num"), value.get("den"))
        elif isinstance(value, CanonicalRational):
            parts = (value.num, value.den)
        else:
            return value
        self.digits -= sum(_component_digits(part) for part in parts)
        if self.digits < 0:
            raise PydanticCustomError(
                "semidefinite.face_digit_envelope",
                "source rationals exceed the admitted aggregate digit envelope",
            )
        return value

    def cell(self, value: object) -> object:
        self.cells -= 1
        return self.scalar(value)

    def row(self, value: object) -> object:
        self.rows -= 1
        return _bounded_array(
            value, min(self.cells, MAX_RATIONAL_MATRIX_AXIS), _cell_error, self.cell
        )

    def matrix(self, value: object) -> object:
        if isinstance(value, RationalMatrix):
            for row in value.entries:
                self.rows -= 1
                self.cells -= len(row)
                if min(self.rows, self.cells) < 0:
                    raise _cell_error()
                for entry in row:
                    self.scalar(entry)
        elif isinstance(value, Mapping) and "entries" in value:
            return {
                **value,
                "entries": _bounded_array(
                    value["entries"],
                    min(self.rows, MAX_RATIONAL_MATRIX_AXIS),
                    _cell_error,
                    self.row,
                ),
            }
        return value

    def equalities(self, value: object) -> object:
        return _bounded_array(
            value, MAX_SEMIDEFINITE_EQUALITIES, _equality_error, self.scalar
        )

    def system(self, value: object) -> object:
        if isinstance(value, RationalSemidefiniteSystem):
            if max(len(value.matrices), len(value.rhs)) > MAX_SEMIDEFINITE_EQUALITIES:
                raise _equality_error()
            if len(value.matrices) * value.order**2 > self.cells:
                raise _cell_error()
            for matrix in value.matrices:
                self.matrix(matrix)
            for rhs in value.rhs:
                self.scalar(rhs)
            return value
        if not isinstance(value, Mapping):
            return value
        system = dict(value)
        order = system.get("order")
        limit = MAX_SEMIDEFINITE_EQUALITIES
        limit_error = _equality_error
        if type(order) is int:
            if not 0 <= order <= MAX_RATIONAL_MATRIX_AXIS:
                raise _cell_error()
            if order and self.cells // order**2 < limit:
                limit = self.cells // order**2
                limit_error = _cell_error
        if "matrices" in system:
            system["matrices"] = _bounded_array(
                system["matrices"], limit, limit_error, self.matrix
            )
        if "rhs" in system:
            system["rhs"] = self.equalities(system["rhs"])
        return system


class SemidefiniteFaceReductionRequest(StrictModel):
    system: RationalSemidefiniteSystem
    multipliers: tuple[CanonicalRational, ...] = Field(
        max_length=MAX_SEMIDEFINITE_EQUALITIES,
        description="Supplied y with nonzero PSD sum y_i A_i and sum y_i b_i = 0.",
    )

    @model_validator(mode="before")
    @classmethod
    def require_aggregate_cells(cls, data: object) -> object:
        """Admit aggregate axes and scalar widths before nested model parsing."""
        if isinstance(data, Mapping):
            budget = _FaceInputBudget()
            data = dict(data)
            if "system" in data:
                data["system"] = budget.system(data["system"])
            if "multipliers" in data:
                data["multipliers"] = budget.equalities(data["multipliers"])
        return canonicalize_json_containers(data)
