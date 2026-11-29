"""Pydantic wire contracts for poset closure, dual, and subposet operations."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from jacobian._models import StrictModel
from jacobian.math.combinatorics.posets.core._models import (
    MAX_POSET_ELEMENTS,
    ElementLabel,
    FinitePoset,
    _require_subset,
)

# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class _SubsetRequest(StrictModel):
    poset: FinitePoset
    subset: tuple[ElementLabel, ...] = Field(
        min_length=1, max_length=MAX_POSET_ELEMENTS
    )

    @model_validator(mode="after")
    def require_subset_in_poset(self) -> Self:
        _require_subset(self.poset, self.subset, allow_empty=False)
        return self


class LowerClosureRequest(_SubsetRequest):
    """Compute the lower closure of a nonempty subset."""


class UpperClosureRequest(_SubsetRequest):
    """Compute the upper closure of a nonempty subset."""


class DualPosetRequest(StrictModel):
    """Compute the dual (order-reversed) of a finite poset."""

    poset: FinitePoset


class InducedSubposetRequest(_SubsetRequest):
    """Restrict the order to a nonempty subset of its carrier."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class LowerClosureResult(StrictModel):
    """The lower closure ↓S = {x : x <= s for some s in S}."""

    poset_digest: str
    subset: tuple[ElementLabel, ...]
    closure: tuple[ElementLabel, ...]
    is_ideal: bool = True


class UpperClosureResult(StrictModel):
    """The upper closure ↑S = {x : s <= x for some s in S}."""

    poset_digest: str
    subset: tuple[ElementLabel, ...]
    closure: tuple[ElementLabel, ...]
    is_filter: bool = True


class DualPosetResult(StrictModel):
    """The dual poset with reversed order."""

    poset: FinitePoset
    transport_map: tuple[ElementLabel, ...]


class InducedSubposetResult(StrictModel):
    """The subposet induced by restricting to a subset of elements."""

    subposet: FinitePoset
    old_to_new: tuple[ElementLabel, ...]
