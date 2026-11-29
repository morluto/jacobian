"""Exact modular subset-sum profiles for indexed integer sequences."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Self

from pydantic import Field, StrictBool, model_validator
from pydantic.json_schema import WithJsonSchema
from pydantic_core import PydanticCustomError

from jacobian._exact import DecimalIntegerEncoding
from jacobian._execution import request_checkpoint
from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.canonical import decimal_digit_width
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.additive.finite_abelian_subset_sum._models import (
    MAX_FINITE_ABELIAN_SUBSET_SUM_ORDER,
    FiniteAbelianSubsetSumRow,
    bounded_finite_abelian_subset_sum_order,
)
from jacobian.math.combinatorics.additive.values import (
    IndexedIntegerSequence,
    IndexSubset,
    indexed_sequence_item_ceiling,
)
from jacobian.math.groups.finite_abelian import (
    FiniteAbelianGroupElement,
    FiniteAbelianProductGroup,
)

# The dense residue recurrence visits exactly n*m cells. Counts never exceed
# 2^n; their bit bound therefore covers every bigint intermediate.
# The modulus ceiling controls the two dense arrays and required m-entry result
# even for an empty source.
MAX_RESIDUE_PROFILE_DP_CELLS = 1_000_000
MAX_RESIDUE_PROFILE_MODULUS = 65_536
MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS = 4_096
MAX_RESIDUE_PROFILE_ITEMS = MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS - 1
MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS = 32_768
MAX_RESIDUE_PROFILE_TOTAL_INPUT_DIGITS = 4_000_000

# A count-only result may use the broader DP envelope.  Canonical witnesses
# retain at most n indices for each of m residues, so witness-bearing requests
# have their own output-sensitive index-slot budget.
MAX_RESIDUE_PROFILE_WITNESS_INDEX_SLOTS = 250_000

# 30103/100000 is a strict upper bound for log_10(2).  The derived character
# ceiling covers every count through 2^(MAX_BITS-1) without constructing it.
MAX_RESIDUE_PROFILE_MULTIPLICITY_DIGITS = (
    MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS - 1
) * 30_103 // 100_000 + 1

ResidueMultiplicity = Annotated[
    int, DecimalIntegerEncoding(max_digits=MAX_RESIDUE_PROFILE_MULTIPLICITY_DIGITS)
]


def _maximum_count_digits(item_count: int) -> int:
    """Return a conservative decimal-digit bound for ``2**item_count``."""
    return item_count * 30_103 // 100_000 + 1


def _raw_source_shape(source: object) -> int | None:
    """Bound a raw indexed source before Pydantic parses its integer strings."""

    if isinstance(source, IndexedIntegerSequence):
        values: list[object] | tuple[object, ...] = source.items
    elif isinstance(source, Mapping):
        raw_values = source.get("items")
        if not isinstance(raw_values, (list, tuple)):
            return None
        values = raw_values
    else:
        return None

    item_count = len(values)
    if item_count + 1 > MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS:
        raise _validation_error(
            "_raw_source_shape",
            "subset multiplicities exceed the 4,096-bit intermediate bound",
        )

    total_digits = 0
    for index, value in enumerate(values):
        if not isinstance(value, str):
            continue
        digit_count = len(value) - value.startswith("-")
        if digit_count > MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS:
            raise _validation_error(
                "_raw_source_shape",
                f"source value at index {index} exceeds the 32,768-digit input bound",
            )
        total_digits += digit_count
        if total_digits > MAX_RESIDUE_PROFILE_TOTAL_INPUT_DIGITS:
            raise _validation_error(
                "_raw_source_shape",
                "subset-sum residue source exceeds the total digit bound",
            )
    return item_count


def _bound_raw_counts(
    counts: object,
    *,
    expected_rows: int | None,
    item_count: int,
) -> None:
    if not isinstance(counts, (list, tuple)):
        return
    if len(counts) > MAX_RESIDUE_PROFILE_MODULUS:
        raise _validation_error(
            "_bound_raw_counts", "residue_counts exceeds the bounded result cardinality"
        )
    if expected_rows is not None and len(counts) != expected_rows:
        raise _validation_error(
            "_bound_raw_counts", "residue_counts must contain exactly modulus rows"
        )

    maximum_count_digits = _maximum_count_digits(item_count)
    for count in counts:
        if not isinstance(count, str):
            continue
        if len(count) > maximum_count_digits:
            raise _validation_error(
                "_bound_raw_counts",
                "residue count exceeds the source-derived multiplicity bound",
            )


def _bound_raw_witnesses(
    witnesses: object,
    *,
    expected_rows: int | None,
    item_count: int,
) -> None:
    if not isinstance(witnesses, (list, tuple)):
        return
    if len(witnesses) > MAX_RESIDUE_PROFILE_MODULUS:
        raise _validation_error(
            "_bound_raw_witnesses",
            "residue_witnesses exceeds the bounded result cardinality",
        )
    if expected_rows is not None and len(witnesses) != expected_rows:
        raise _validation_error(
            "_bound_raw_witnesses",
            "residue_witnesses must contain exactly modulus rows",
        )

    index_slots = 0
    for witness in witnesses:
        if isinstance(witness, IndexSubset):
            indices: list[object] | tuple[object, ...] = witness.indices
        elif isinstance(witness, Mapping):
            raw_indices = witness.get("indices")
            if not isinstance(raw_indices, (list, tuple)):
                continue
            indices = raw_indices
        else:
            continue
        if len(indices) > item_count:
            raise _validation_error(
                "_bound_raw_witnesses",
                "one residue witness exceeds the retained source length",
            )
        for index in indices:
            if type(index) is int and not 0 <= index < item_count:
                raise _validation_error(
                    "_bound_raw_witnesses",
                    "residue witness index lies outside the retained source",
                )
        index_slots += len(indices)
        if index_slots > MAX_RESIDUE_PROFILE_WITNESS_INDEX_SLOTS:
            raise _validation_error(
                "_bound_raw_witnesses",
                "residue witnesses exceed the 250,000 index-slot storage bound",
            )


class SubsetSumResidueProfileRequest(StrictModel):
    """Request a complete indexed-subset multiplicity profile in ``Z/mZ``."""

    source: (
        Annotated[
            IndexedIntegerSequence,
            WithJsonSchema(indexed_sequence_item_ceiling(MAX_RESIDUE_PROFILE_ITEMS)),
        ]
        | None
    ) = Field(
        default=None,
        description=(
            "A materialized indexed integer tuple for cyclic Z/mZ requests. "
            "At most 4,095 positions are admitted; every integer carries at most "
            "32,768 digits, and the derived DP, witness, and result budgets are "
            "checked jointly with the modulus. Omit this field for product-group "
            "requests."
        ),
    )
    modulus: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RESIDUE_PROFILE_MODULUS,
        strict=True,
        description=(
            "Positive modulus for cyclic Z/mZ requests. The complete result "
            "has exactly this many residue counts, in order from residue 0 "
            "through modulus-1. Omit this field for product-group requests."
        ),
    )
    include_empty_subset: StrictBool = Field(
        description=(
            "Whether the empty index subset contributes one representation "
            "to residue 0."
        )
    )
    include_witnesses: StrictBool = Field(
        default=False,
        description=(
            "Return one canonical attaining index subset for every reachable "
            "residue, minimizing sum(2**i for i in I); witness-bearing requests "
            "use a stricter output budget."
        ),
    )
    group: FiniteAbelianProductGroup | None = None
    sequence: tuple[FiniteAbelianGroupElement, ...] | None = Field(
        default=None, max_length=MAX_RESIDUE_PROFILE_ITEMS
    )

    @model_validator(mode="before")
    @classmethod
    def bound_raw_source(cls, value: object) -> object:
        """Reject impossible source containers before nested scalar parsing.

        Running a before validator moves field validation into Python
        mode, where decoded JSON arrays no longer coerce to the declared
        tuple shapes; normalize the source value list to a tuple on a
        copied path so JSON invocation keeps working while the stored
        sequence stays canonical.
        """

        if isinstance(value, Mapping):
            _raw_source_shape(value.get("source"))
        return canonicalize_json_containers(value)

    @model_validator(mode="after")
    def require_one_domain(self) -> Self:
        product_mode = self.group is not None or self.sequence is not None
        if product_mode:
            if self.group is None or self.sequence is None:
                raise _validation_error(
                    "request_shape", "group and sequence are required together"
                )
            if self.include_witnesses:
                raise _validation_error(
                    "witness_domain", "product-group profiles do not support witnesses"
                )
            if self.source is not None or self.modulus is not None:
                raise _validation_error(
                    "request_shape", "product and cyclic inputs cannot be mixed"
                )
            if any(element.group != self.group for element in self.sequence):
                raise _validation_error(
                    "group_binding",
                    "every sequence element must use the supplied group",
                )
        elif self.source is None or self.modulus is None:
            raise _validation_error(
                "request_shape", "cyclic requests require source and modulus"
            )
        return self


class SubsetSumResidueProfileResult(StrictModel):
    """A complete exact residue profile bound to its indexed source."""

    source: Annotated[
        IndexedIntegerSequence,
        WithJsonSchema(indexed_sequence_item_ceiling(MAX_RESIDUE_PROFILE_ITEMS)),
    ]
    modulus: int = Field(ge=1, le=MAX_RESIDUE_PROFILE_MODULUS, strict=True)
    include_empty_subset: StrictBool
    include_witnesses: StrictBool
    residue_counts: tuple[ResidueMultiplicity, ...] = Field(
        default=(),
        min_length=0,
        max_length=MAX_RESIDUE_PROFILE_MODULUS,
        description=(
            "Exact subset multiplicities indexed by residues 0 through modulus-1."
        ),
    )
    residue_witnesses: tuple[IndexSubset | None, ...] | None = Field(
        default=None,
        description=(
            "When requested, one attaining index subset minimizing "
            "sum(2**i for i in I) per reachable residue, and null for each "
            "unreachable residue."
        ),
    )
    group: FiniteAbelianProductGroup | None = None
    sequence: tuple[FiniteAbelianGroupElement, ...] | None = Field(
        default=None, max_length=MAX_RESIDUE_PROFILE_ITEMS
    )
    support_size: int | None = Field(default=None, ge=0, le=4096)
    covers_group: StrictBool | None = None
    group_rows: tuple[FiniteAbelianSubsetSumRow, ...] | None = Field(
        default=None, max_length=MAX_FINITE_ABELIAN_SUBSET_SUM_ORDER
    )

    @model_validator(mode="before")
    @classmethod
    def bound_raw_result(cls, value: object) -> object:
        """Reject oversized forged result containers before nested parsing."""

        if not isinstance(value, Mapping):
            return value
        prepared = value

        source_shape = _raw_source_shape(prepared.get("source"))
        item_count = (
            source_shape
            if source_shape is not None
            else MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS - 1
        )
        raw_modulus = prepared.get("modulus")
        expected_rows = (
            raw_modulus
            if type(raw_modulus) is int
            and 1 <= raw_modulus <= MAX_RESIDUE_PROFILE_MODULUS
            else None
        )
        product_mode = (
            prepared.get("group") is not None or prepared.get("group_rows") is not None
        )
        counts = prepared.get("residue_counts")
        witnesses = prepared.get("residue_witnesses")
        if product_mode and not (
            (isinstance(counts, (list, tuple)) and counts) or witnesses is not None
        ):
            return canonicalize_json_containers(prepared)

        _bound_raw_counts(
            counts,
            expected_rows=expected_rows,
            item_count=item_count,
        )
        _bound_raw_witnesses(
            witnesses,
            expected_rows=expected_rows,
            item_count=item_count,
        )
        return canonicalize_json_containers(prepared)

    @model_validator(mode="after")
    def require_structural_shape(self) -> Self:
        if (
            self.group is not None
            or self.sequence is not None
            or self.group_rows is not None
            or self.support_size is not None
            or self.covers_group is not None
        ):
            self._require_product_profile()
            return self
        if self.source is None or self.modulus is None:
            raise _validation_error(
                "result_shape", "cyclic result fields are required together"
            )
        if self.include_witnesses != (self.residue_witnesses is not None):
            raise _validation_error(
                "result_shape",
                "residue_witnesses presence must match include_witnesses",
            )
        if len(self.residue_counts) != self.modulus:
            raise _validation_error(
                "result_shape",
                "residue_counts must contain exactly modulus rows",
            )
        item_count = len(self.source.items)
        if (
            item_count > MAX_RESIDUE_PROFILE_ITEMS
            or sum(self.residue_counts)
            != (1 << item_count) - (not self.include_empty_subset)
            or any(count < 0 for count in self.residue_counts)
        ):
            raise _validation_error(
                "result_shape",
                "residue multiplicities must account for every permitted subset",
            )
        residues = tuple(value % self.modulus for value in self.source.items)
        inclusive_counts = self.residue_counts
        if not self.include_empty_subset:
            inclusive_counts = (inclusive_counts[0] + 1, *inclusive_counts[1:])
        # Complementing every index maps residue r to the full sum minus r.
        full_sum = sum(residues) % self.modulus
        if any(
            count != inclusive_counts[(full_sum - residue) % self.modulus]
            for residue, count in enumerate(inclusive_counts)
        ):
            raise _validation_error(
                "count_symmetry",
                "residue multiplicities must respect subset complementation",
            )
        # Adding any subset of the zero-residue positions leaves the sum unchanged.
        zero_mask = (1 << residues.count(0)) - 1
        if zero_mask and any(count & zero_mask for count in inclusive_counts):
            raise _validation_error(
                "zero_factor",
                "residue multiplicities must account for every choice of zero-residue positions",
            )
        if self.residue_witnesses is not None:
            if len(self.residue_witnesses) != self.modulus:
                raise _validation_error(
                    "result_shape",
                    "residue_witnesses must contain exactly modulus rows",
                )
            if item_count * self.modulus > MAX_RESIDUE_PROFILE_WITNESS_INDEX_SLOTS:
                raise _validation_error(
                    "result_shape",
                    "residue witness replay exceeds the admitted storage bound",
                )
            expected = _first_residue_witnesses(
                residues, self.modulus, self.include_empty_subset
            )
            if expected != self.residue_witnesses or any(
                (count > 0) != (witness is not None)
                for count, witness in zip(self.residue_counts, expected, strict=True)
            ):
                raise _validation_error(
                    "result_shape",
                    "each reachable residue requires its first attaining subset",
                )
        return self

    def _require_product_profile(self) -> None:
        if self.group is None or self.sequence is None or self.group_rows is None:
            raise _validation_error(
                "result_shape", "product result fields are required together"
            )
        if (
            self.residue_counts
            or self.source.items
            or self.modulus != 1
            or self.residue_witnesses is not None
            or self.include_witnesses
        ):
            raise _validation_error(
                "result_shape",
                "product results cannot contain cyclic fields or witnesses",
            )
        if any(element.group != self.group for element in self.sequence) or any(
            row.element.group != self.group for row in self.group_rows
        ):
            raise _validation_error(
                "group_binding", "all profile elements must use the supplied group"
            )
        if self.support_size is None or self.covers_group is None:
            raise _validation_error(
                "result_shape", "product results require support size and coverage"
            )
        order = bounded_finite_abelian_subset_sum_order(self.group)
        if order is None:
            raise _validation_error(
                "result_shape",
                "product result group order exceeds 4,096",
            )
        if self.support_size != sum(
            row.multiplicity > 0 for row in self.group_rows
        ) or self.covers_group != (self.support_size == order):
            raise _validation_error(
                "result_shape",
                "support and coverage must agree with complete row counts",
            )
        if sum(row.multiplicity for row in self.group_rows) != (
            1 << len(self.sequence)
        ) - (not self.include_empty_subset):
            raise _validation_error(
                "result_shape",
                "group multiplicities must account for every permitted subset",
            )
        coordinates = tuple(row.element.coordinates for row in self.group_rows)
        if len(coordinates) != order or coordinates != tuple(sorted(set(coordinates))):
            raise _validation_error(
                "result_shape",
                "product rows must enumerate the group in canonical order",
            )

    @classmethod
    def _from_kernel(
        cls,
        source: IndexedIntegerSequence,
        modulus: int,
        include_empty_subset: bool,
        include_witnesses: bool,
        residue_counts: tuple[ResidueMultiplicity, ...],
        residue_witnesses: tuple[IndexSubset | None, ...] | None,
    ) -> Self:
        """Construct output whose mathematical invariants the kernel established."""

        return cls.model_construct(
            source=source,
            modulus=modulus,
            include_empty_subset=include_empty_subset,
            include_witnesses=include_witnesses,
            residue_counts=residue_counts,
            residue_witnesses=residue_witnesses,
        )


def _subset_from_mask(mask: int) -> IndexSubset:
    indices: list[int] = []
    while mask:
        bit = mask & -mask
        indices.append(bit.bit_length() - 1)
        mask ^= bit
    return IndexSubset(indices=tuple(indices))


def _first_residue_witnesses(
    residues: tuple[int, ...], modulus: int, include_empty_subset: bool
) -> tuple[IndexSubset | None, ...]:
    """Record first attainment by increasing highest subset index."""
    masks = {0: 0}
    reachable = 1
    residue_bits = (1 << modulus) - 1
    nonempty_zero: int | None = None
    for index, residue in enumerate(residues):
        request_checkpoint("during residue witness reachability")
        bit = 1 << index
        if not include_empty_subset and nonempty_zero is None:
            prior = masks.get((-residue) % modulus)
            if prior is not None:
                nonempty_zero = prior | bit
        shifted = (
            (reachable << residue) | (reachable >> (modulus - residue))
        ) & residue_bits
        new = shifted & ~reachable
        while new:
            lowest = new & -new
            target = lowest.bit_length() - 1
            # Translation is bijective, and every newly appended mask is
            # greater than every mask from the earlier prefix.
            masks[target] = masks[(target - residue) % modulus] | bit
            new ^= lowest
        reachable |= shifted
        if reachable == residue_bits and (
            include_empty_subset or nonempty_zero is not None
        ):
            break
    if not include_empty_subset:
        if nonempty_zero is None:
            del masks[0]
        else:
            masks[0] = nonempty_zero
    return tuple(
        _subset_from_mask(masks[r]) if r in masks else None for r in range(modulus)
    )


def _count_residues(
    residues: tuple[int, ...], modulus: int, include_empty_subset: bool
) -> tuple[ResidueMultiplicity, ...]:
    counts = [1] + [0] * (modulus - 1)
    zero_count = 0
    for residue in residues:
        request_checkpoint("during subset-sum residue counting")
        if residue == 0:
            zero_count += 1
            continue
        # Keep the old row intact while adding its cyclic shift.
        boundary = modulus - residue
        shifted = counts[boundary:] + counts[:boundary]
        counts = [
            existing + added for existing, added in zip(counts, shifted, strict=True)
        ]
    if zero_count:
        counts = [count << zero_count for count in counts]
    if not include_empty_subset:
        counts[0] -= 1
    return tuple(counts)


def subset_sum_residue_profile(
    source: IndexedIntegerSequence | None,
    modulus: int | None,
    include_empty_subset: bool,
    include_witnesses: bool = False,
    *,
    group: FiniteAbelianProductGroup | None = None,
    sequence: tuple[FiniteAbelianGroupElement, ...] | None = None,
) -> SubsetSumResidueProfileResult:
    """Return every exact indexed-subset multiplicity modulo ``m``."""
    if group is not None or sequence is not None:
        if (
            group is None
            or sequence is None
            or source is not None
            or modulus is not None
        ):
            raise OperationDomainValidationError(
                location=("group", "sequence"),
                code="additive_combinatorics.subset_sum_residue.group_shape",
                message="finite abelian requests require group and sequence only",
            )
        from jacobian.math.combinatorics.additive.finite_abelian_subset_sum.operations import (
            finite_abelian_subset_sum_profile,
        )

        if type(include_witnesses) is not bool or include_witnesses:
            raise OperationDomainValidationError(
                location=("include_witnesses",),
                code="additive_combinatorics.subset_sum_residue.witness_domain",
                message="product-group profiles require include_witnesses=False",
            )
        return finite_abelian_subset_sum_profile(group, sequence, include_empty_subset)
    if source is None or modulus is None:
        raise OperationDomainValidationError(
            location=("source", "modulus"),
            code="additive_combinatorics.subset_sum_residue.request_shape",
            message="cyclic requests require source and modulus",
        )
    _admit_subset_sum_residue_profile(
        source, modulus, include_empty_subset, include_witnesses
    )
    residues = tuple(value % modulus for value in source.items)
    return SubsetSumResidueProfileResult._from_kernel(
        source,
        modulus,
        include_empty_subset,
        include_witnesses,
        residue_counts=_count_residues(residues, modulus, include_empty_subset),
        residue_witnesses=(
            _first_residue_witnesses(residues, modulus, include_empty_subset)
            if include_witnesses
            else None
        ),
    )


def _admit_subset_sum_residue_profile(
    source: IndexedIntegerSequence,
    modulus: int,
    include_empty_subset: bool,
    include_witnesses: bool,
) -> None:
    """Admit one native residue profile before running the dense recurrence."""

    if type(modulus) is not int or not 1 <= modulus <= MAX_RESIDUE_PROFILE_MODULUS:
        raise OperationDomainValidationError(
            location=("modulus",),
            code="additive_combinatorics.subset_sum_residue.modulus_domain",
            message=(
                "subset-sum residue modulus must be an integer between 1 and "
                f"{MAX_RESIDUE_PROFILE_MODULUS:,}"
            ),
        )
    if type(include_empty_subset) is not bool or type(include_witnesses) is not bool:
        raise OperationDomainValidationError(
            location=("include_empty_subset", "include_witnesses"),
            code="additive_combinatorics.subset_sum_residue.boolean_domain",
            message="subset-sum residue flags must be booleans",
        )
    if (
        type(source) is not IndexedIntegerSequence
        or type(getattr(source, "items", None)) is not tuple
    ):
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.subset_sum_residue.source_shape",
            message="source must be a canonical indexed integer sequence",
        )
    item_count = len(source.items)
    if item_count + 1 > MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS:
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.subset_sum_residue.multiplicity_bound",
            message="subset multiplicities exceed the 4,096-bit intermediate bound",
        )
    total_input_digits = 0
    for index, value in enumerate(source.items):
        if type(value) is not int:
            raise OperationDomainValidationError(
                location=("source", index),
                code="additive_combinatorics.subset_sum_residue.source_integer",
                message="source items must be exact integers",
            )
        if abs(value) >= 10**MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS:
            raise OperationDomainValidationError(
                location=("source", index),
                code="additive_combinatorics.subset_sum_residue.integer_bound",
                message=f"source value at index {index} exceeds the 32,768-digit input bound",
            )
        total_input_digits += decimal_digit_width(value)
    if total_input_digits > MAX_RESIDUE_PROFILE_TOTAL_INPUT_DIGITS:
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.subset_sum_residue.total_digit_bound",
            message=(
                "subset-sum residue source exceeds the "
                f"{MAX_RESIDUE_PROFILE_TOTAL_INPUT_DIGITS:,}-digit allocation bound"
            ),
        )
    dp_cells = item_count * modulus
    if dp_cells > MAX_RESIDUE_PROFILE_DP_CELLS:
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.subset_sum_residue.dp_bound",
            message="subset-sum residue DP exceeds the 1,000,000-cell work bound",
        )
    if include_witnesses and dp_cells > MAX_RESIDUE_PROFILE_WITNESS_INDEX_SLOTS:
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.subset_sum_residue.witness_bound",
            message="residue witnesses exceed the 250,000 index-slot storage bound",
        )


__all__ = [
    "MAX_RESIDUE_PROFILE_DP_CELLS",
    "MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS",
    "MAX_RESIDUE_PROFILE_ITEMS",
    "MAX_RESIDUE_PROFILE_MODULUS",
    "MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS",
    "MAX_RESIDUE_PROFILE_TOTAL_INPUT_DIGITS",
    "MAX_RESIDUE_PROFILE_WITNESS_INDEX_SLOTS",
    "SubsetSumResidueProfileRequest",
    "SubsetSumResidueProfileResult",
    "subset_sum_residue_profile",
]


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"additive_combinatorics.{reason}", message)
