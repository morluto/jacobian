"""Bounded completion search shared by cyclic difference-set claims."""

import math
from dataclasses import dataclass

from jacobian._execution import request_checkpoint

MAX_CYCLIC_DIFFERENCE_SET_MODULUS = 4_096
MAX_DIFFERENCE_SET_EXTENSION_CANDIDATES = 50_000
MAX_DIFFERENCE_SET_ADDITIONAL_ELEMENTS = 3


@dataclass(frozen=True, slots=True)
class _ExtensionSearch:
    base: tuple[int, ...]
    target_order: int

    @property
    def modulus(self) -> int:
        return self.target_order * (self.target_order - 1) + 1

    @property
    def additional(self) -> int:
        return self.target_order - len(self.base)

    @property
    def candidate_count(self) -> int:
        return math.comb(self.modulus - len(self.base), self.additional)

    def find(self) -> tuple[int, ...] | None:
        request_checkpoint("before cyclic difference-set extension search")
        modulus = self.modulus
        initial_mask = _initial_difference_mask(self.base, modulus)
        if initial_mask is None:
            return None
        if not self.additional:
            return self.base
        base_set = set(self.base)
        available = tuple(value for value in range(modulus) if value not in base_set)
        return _visit_extensions(
            self.base, initial_mask, 0, available, self.target_order, modulus
        )


def _initial_difference_mask(residues: tuple[int, ...], modulus: int) -> int | None:
    mask = 0
    for left in residues:
        for right in residues:
            if left == right:
                continue
            residue = (left - right) % modulus
            bit = 1 << residue
            if residue == 0 or mask & bit:
                return None
            mask |= bit
    return mask


def _extended_difference_mask(
    selected: tuple[int, ...],
    mask: int,
    candidate: int,
    modulus: int,
) -> int | None:
    result = mask
    for existing in selected:
        for difference in (
            (candidate - existing) % modulus,
            (existing - candidate) % modulus,
        ):
            bit = 1 << difference
            if difference == 0 or result & bit:
                return None
            result |= bit
    return result


def _visit_extensions(
    selected: tuple[int, ...],
    mask: int,
    start: int,
    available: tuple[int, ...],
    target_order: int,
    modulus: int,
) -> tuple[int, ...] | None:
    remaining = target_order - len(selected)
    if remaining == 0:
        # Candidate positions increase along each search path, but the fixed
        # base may contain values above newly selected candidates. Keep paths
        # cheap and canonicalize only the completed witness.
        return tuple(sorted(selected))
    for position in range(start, len(available) - remaining + 1):
        if position % 64 == 0:
            request_checkpoint("during cyclic difference-set extension search")
        candidate = available[position]
        local_mask = _extended_difference_mask(selected, mask, candidate, modulus)
        if local_mask is None:
            continue
        found = _visit_extensions(
            (*selected, candidate),
            local_mask,
            position + 1,
            available,
            target_order,
            modulus,
        )
        if found is not None:
            return found
    return None
