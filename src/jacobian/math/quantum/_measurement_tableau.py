"""Signed Pauli membership on the canonical tableaux of measured states."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

from pydantic_core import PydanticCustomError

if TYPE_CHECKING:
    from jacobian.math.quantum._models import ExactQubitPauli, StabilizerCodeValue


class PauliRow(NamedTuple):
    x: int
    z: int
    phase: int

    @classmethod
    def from_pauli(cls, pauli: ExactQubitPauli) -> PauliRow:
        x = sum(bit << i for i, bit in enumerate(pauli.phase_free.x_bits))
        z = sum(bit << i for i, bit in enumerate(pauli.phase_free.z_bits))
        return cls(x, z, pauli.phase)

    def product(self, other: PauliRow) -> PauliRow:
        phase = self.phase + other.phase + 2 * (self.z & other.x).bit_count()
        return PauliRow(self.x ^ other.x, self.z ^ other.z, phase % 4)

    def anticommutes(self, other: PauliRow) -> bool:
        return bool(((self.x & other.z) ^ (self.z & other.x)).bit_count() % 2)

    def hermitian(self) -> bool:
        return (self.phase + (self.x & self.z).bit_count()) % 2 == 0


class MeasurementTableau:
    """An RREF stabilizer basis in x-then-z order, with the X bits stored low."""

    def __init__(self, state: StabilizerCodeValue) -> None:
        self.width = len(state.group.register.qubit_ids)
        self.rows = tuple(PauliRow.from_pauli(g) for g in state.group.generators)
        coordinates = tuple(row.x | (row.z << self.width) for row in self.rows)
        self.pivots = tuple(bits & -bits for bits in coordinates)
        pivot_mask = sum(self.pivots)
        if (
            len(self.rows) != self.width
            or not self.pivots
            or not self.pivots[0]
            or any(a >= b for a, b in pairwise(self.pivots))
            or any(
                (bits & pivot_mask) != pivot
                for bits, pivot in zip(coordinates, self.pivots, strict=True)
            )
            or any(not row.hermitian() for row in self.rows)
            or any(
                row.anticommutes(other)
                for i, row in enumerate(self.rows)
                for other in self.rows[:i]
            )
        ):
            raise PydanticCustomError(
                "stabilizer.measurement_state_basis",
                "a measured state requires a canonical commuting Hermitian basis",
            )

    def signed_relation(self, target: PauliRow) -> tuple[tuple[int, ...], int] | None:
        coordinates = target.x | (target.z << self.width)
        bits = tuple(int(bool(coordinates & pivot)) for pivot in self.pivots)
        residual = target
        for row, selected in zip(self.rows, bits, strict=True):
            if selected:
                residual = residual.product(row)
        if residual.x or residual.z or residual.phase not in (0, 2):
            return None
        return bits, residual.phase

    def contains(self, target: PauliRow, phase: int = 0) -> bool:
        relation = self.signed_relation(target)
        return relation is not None and relation[1] == phase

    def projects_onto(
        self,
        observable: PauliRow,
        positive: MeasurementTableau,
        negative: MeasurementTableau,
    ) -> bool:
        pivot = next((r for r in self.rows if r.anticommutes(observable)), None)
        if (
            pivot is None
            or not positive.contains(observable)
            or not negative.contains(observable, 2)
        ):
            return False
        # The commuting subgroup has dimension n-1. Removing the pivot and
        # cancelling its anticommutation in each remaining row gives a basis.
        for row in self.rows:
            if row == pivot:
                continue
            inherited = row.product(pivot) if row.anticommutes(observable) else row
            if not positive.contains(inherited) or not negative.contains(inherited):
                return False
        return True
