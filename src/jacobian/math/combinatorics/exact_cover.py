"""Canonical values and results for bounded generalized exact cover."""

from __future__ import annotations

import time
import unicodedata
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._digest import Sha256Digest
from jacobian._execution import (
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
    request_execution,
)
from jacobian._models import StrictModel
from jacobian.canonical import canonicalize_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._labels import OpaqueLabel


def _combinatorics_validation_error(message: str) -> PydanticCustomError:
    lowered = message.lower()
    code = "combinatorics.exact_cover_invariant"
    if "bound" in lowered or "count" in lowered or "limit" in lowered:
        code = "combinatorics.exact_cover_bound"
    return PydanticCustomError(code, message, {})


def _exact_cover_domain_error(
    location: tuple[str | int, ...], message: str
) -> OperationDomainValidationError:
    """Build the typed semantic rejection for one exact-cover operation body.

    ``_combinatorics_validation_error`` returns a ``PydanticCustomError``,
    which is the correct signal inside a Pydantic validator but an untyped
    ``ValueError`` when raised from an operation or kernel body. Semantic
    failures discovered after parsing use this owner-typed error instead.
    """

    lowered = message.lower()
    code = "combinatorics.exact_cover_invariant"
    if "bound" in lowered or "count" in lowered or "limit" in lowered:
        code = "combinatorics.exact_cover_bound"
    return OperationDomainValidationError(location=location, code=code, message=message)


MAX_EXACT_COVER_ITEMS = 4_096
MAX_EXACT_COVER_PRIMARY_ITEMS = MAX_EXACT_COVER_ITEMS
MAX_EXACT_COVER_SECONDARY_ITEMS = MAX_EXACT_COVER_ITEMS
MAX_EXACT_COVER_ROWS = 4_096
MAX_EXACT_COVER_INCIDENCES = 65_536

# A million-node adversarial pass is too slow to repeat at the public boundary;
# 100,000 nodes per pass is a measured conservative execution fallback,
# independent of the broader 4096-item representation bound.
MAX_EXACT_COVER_SEARCH_NODES_PER_PASS = 100_000
_MINIMUM_EXACT_COVER_WALL_SECONDS = 60.0
_MINIMUM_EXACT_COVER_WORK_LIMIT = 256 * 100_000 * 64

ExactCoverSearchStatus = Literal["FOUND", "NO_COVER", "UNKNOWN"]
MinimumExactCoverStatus = Literal["EXACT", "INFEASIBLE", "BOUNDED"]


def _require_canonical_labels(labels: tuple[str, ...], role: str) -> None:
    if any(not unicodedata.is_normalized("NFC", label) for label in labels):
        raise _combinatorics_validation_error(f"{role} must use Unicode NFC")
    if labels != tuple(sorted(set(labels))):
        raise _combinatorics_validation_error(f"{role} must be sorted and unique")


class ExactCoverRow(StrictModel):
    """One identified finite row in a generalized exact-cover instance."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "One materialized incidence row. `row_id` is an opaque unique "
                "identifier; `items` must be sorted, unique Unicode-NFC labels. "
                "Every item is declared by the enclosing instance. Duplicate "
                "incidences are rejected rather than normalized."
            )
        }
    )

    row_id: OpaqueLabel
    items: tuple[OpaqueLabel, ...] = Field(max_length=MAX_EXACT_COVER_ITEMS)

    @model_validator(mode="after")
    def require_canonical_row(self) -> Self:
        if not unicodedata.is_normalized("NFC", self.row_id):
            raise _combinatorics_validation_error("row IDs must use Unicode NFC")
        _require_canonical_labels(self.items, "row items")
        return self


class GeneralizedExactCoverInstance(StrictModel):
    """A materialized finite primary/secondary exact-cover instance.

    A selected row family must cover every primary item exactly once and every
    secondary item at most once. Rows that contain no primary item are valid
    incidence data but are irrelevant to feasibility and are never selected by
    the canonical search.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Canonical materialized generalized exact cover. Primary and "
                "secondary item labels are disjoint, sorted, unique, and use "
                "Unicode NFC. Rows are sorted by unique row ID; each row's item "
                "labels are sorted and unique and must be declared. Rows with "
                "different IDs remain distinct candidates even when their item "
                "sets agree. At most "
                f"{MAX_EXACT_COVER_ITEMS} total items, {MAX_EXACT_COVER_ROWS} "
                f"rows, and {MAX_EXACT_COVER_INCIDENCES} incidences are admitted."
            )
        }
    )

    primary_items: tuple[OpaqueLabel, ...] = Field(
        max_length=MAX_EXACT_COVER_PRIMARY_ITEMS,
        description=(
            "Items that a solution covers exactly once, in sorted unique "
            "Unicode-NFC order. The empty tuple is allowed."
        ),
    )
    secondary_items: tuple[OpaqueLabel, ...] = Field(
        max_length=MAX_EXACT_COVER_SECONDARY_ITEMS,
        description=(
            "Items that a solution covers at most once, in sorted unique "
            "Unicode-NFC order."
        ),
    )
    rows: tuple[ExactCoverRow, ...] = Field(
        max_length=MAX_EXACT_COVER_ROWS,
        description="Materialized rows in increasing row-ID order.",
    )

    @model_validator(mode="after")
    def require_canonical_instance(self) -> Self:
        _require_canonical_labels(self.primary_items, "primary items")
        _require_canonical_labels(self.secondary_items, "secondary items")
        if set(self.primary_items) & set(self.secondary_items):
            raise _combinatorics_validation_error(
                "primary and secondary items must be disjoint"
            )
        if len(self.primary_items) + len(self.secondary_items) > MAX_EXACT_COVER_ITEMS:
            raise _combinatorics_validation_error(
                f"an exact-cover instance has at most {MAX_EXACT_COVER_ITEMS} items"
            )

        row_ids = tuple(row.row_id for row in self.rows)
        _require_canonical_labels(row_ids, "row IDs")
        declared = set(self.primary_items) | set(self.secondary_items)
        incidence_count = 0
        for row in self.rows:
            if not set(row.items) <= declared:
                raise _combinatorics_validation_error(
                    "every row item must be declared by the instance"
                )
            incidence_count += len(row.items)
        if incidence_count > MAX_EXACT_COVER_INCIDENCES:
            raise _combinatorics_validation_error(
                "exact-cover incidence count exceeds the "
                f"{MAX_EXACT_COVER_INCIDENCES}-incidence bound"
            )
        return self


def exact_cover_instance_digest(instance: GeneralizedExactCoverInstance) -> str:
    payload = instance.model_dump(mode="json")
    return "sha256:" + sha256(canonicalize_json(payload)).hexdigest()


class GeneralizedExactCoverShard(StrictModel):
    """One semantic fixed-row prefix in the canonical exact-cover traversal."""

    instance_digest: Annotated[Sha256Digest, Field(strict=False)]
    operation_id: Literal["combinatorics.generalized_exact_cover.find"] = (
        "combinatorics.generalized_exact_cover.find"
    )
    traversal_version: Literal[1] = 1
    fixed_row_prefix: tuple[OpaqueLabel, ...] = Field(
        max_length=MAX_EXACT_COVER_PRIMARY_ITEMS
    )


class GeneralizedExactCoverRequest(StrictModel):
    """Find one generalized exact cover under a deterministic node limit."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Find one row family covering each primary item exactly once "
                "and each secondary item at most once. A node-limit stop returns "
                "UNKNOWN with canonical unresolved frontier shards for deterministic "
                "continuation; NO_COVER requires exhaustive completion."
            )
        }
    )

    instance: GeneralizedExactCoverInstance
    shard: GeneralizedExactCoverShard | None = None
    search_node_limit: StrictInt = Field(
        default=100_000,
        ge=1,
        le=MAX_EXACT_COVER_SEARCH_NODES_PER_PASS,
        description=(
            "Maximum partial selected-row families visited in one deterministic "
            "search pass, including the root and terminal states."
        ),
    )


class ExactCoverItemMultiplicity(StrictModel):
    """One item's reconstructed multiplicity in a selected-row family."""

    item_id: OpaqueLabel
    kind: Literal["PRIMARY", "SECONDARY"]
    multiplicity: StrictInt = Field(ge=0, le=1)

    @model_validator(mode="after")
    def require_canonical_item_id(self) -> Self:
        if not unicodedata.is_normalized("NFC", self.item_id):
            raise _combinatorics_validation_error(
                "item multiplicity IDs must use Unicode NFC"
            )
        return self


def _expected_coverage(
    instance: GeneralizedExactCoverInstance,
    selected_row_ids: tuple[str, ...],
) -> tuple[ExactCoverItemMultiplicity, ...]:
    if selected_row_ids != tuple(sorted(set(selected_row_ids))):
        raise _combinatorics_validation_error(
            "selected row IDs must be sorted and unique"
        )
    rows_by_id = {row.row_id: row for row in instance.rows}
    if any(row_id not in rows_by_id for row_id in selected_row_ids):
        raise _combinatorics_validation_error(
            "every selected row ID must be declared by the instance"
        )

    primary = set(instance.primary_items)
    counts = dict.fromkeys((*instance.primary_items, *instance.secondary_items), 0)
    for row_id in selected_row_ids:
        row = rows_by_id[row_id]
        if not primary.intersection(row.items):
            raise _combinatorics_validation_error(
                "a canonical witness omits rows with no primary item"
            )
        for item in row.items:
            counts[item] += 1

    if any(counts[item] != 1 for item in instance.primary_items):
        raise _combinatorics_validation_error(
            "a FOUND witness must cover every primary item exactly once"
        )
    if any(counts[item] > 1 for item in instance.secondary_items):
        raise _combinatorics_validation_error(
            "a FOUND witness must cover every secondary item at most once"
        )

    return tuple(
        ExactCoverItemMultiplicity(
            item_id=item,
            kind="PRIMARY",
            multiplicity=counts[item],
        )
        for item in instance.primary_items
    ) + tuple(
        ExactCoverItemMultiplicity(
            item_id=item,
            kind="SECONDARY",
            multiplicity=counts[item],
        )
        for item in instance.secondary_items
    )


class GeneralizedExactCoverResult(StrictModel):
    """One checked cover, exact nonexistence, or an honest non-conclusion."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Source-bound generalized exact-cover result. FOUND carries a "
                "canonical selected-row family and every declared item's "
                "reconstructed multiplicity. NO_COVER is accepted only after "
                "the producer has exhausted the admitted search. UNKNOWN records "
                "only that this execution made no mathematical conclusion within "
                "the retained node limit."
            )
        }
    )

    instance: GeneralizedExactCoverInstance
    search_node_limit: StrictInt = Field(ge=1, le=MAX_EXACT_COVER_SEARCH_NODES_PER_PASS)
    status: ExactCoverSearchStatus
    source_shard: GeneralizedExactCoverShard | None = None
    selected_row_ids: tuple[OpaqueLabel, ...] | None = Field(
        default=None,
        max_length=MAX_EXACT_COVER_PRIMARY_ITEMS,
        description=(
            "Canonical selected row IDs for FOUND; absent for NO_COVER and UNKNOWN."
        ),
    )
    item_multiplicities: tuple[ExactCoverItemMultiplicity, ...] | None = Field(
        default=None,
        max_length=MAX_EXACT_COVER_ITEMS,
        description=(
            "One reconstructed multiplicity for every declared item in primary-"
            "then-secondary order for FOUND; absent otherwise."
        ),
    )
    searched_node_count: StrictInt = Field(default=1, ge=1, le=2_147_483_647)
    unresolved_frontier: tuple[GeneralizedExactCoverShard, ...] = Field(
        default=(), max_length=MAX_EXACT_COVER_INCIDENCES
    )

    @model_validator(mode="after")
    def require_result_shape(self) -> Self:
        expected_digest = exact_cover_instance_digest(self.instance)
        if (
            self.source_shard is not None
            and self.source_shard.instance_digest != expected_digest
        ):
            raise _combinatorics_validation_error(
                "source shard must bind the retained exact-cover instance digest"
            )
        if self.status == "FOUND":
            if self.selected_row_ids is None or self.item_multiplicities is None:
                raise _combinatorics_validation_error(
                    "a FOUND result must carry selected rows and item multiplicities"
                )
            if self.unresolved_frontier:
                raise _combinatorics_validation_error(
                    "a FOUND result cannot retain an unresolved frontier"
                )
            return self

        if self.selected_row_ids is not None or self.item_multiplicities is not None:
            raise _combinatorics_validation_error(
                "only a FOUND result may carry a selected-row family"
            )

        if self.status == "UNKNOWN":
            if not self.unresolved_frontier:
                raise _combinatorics_validation_error(
                    "an UNKNOWN result must retain its unresolved frontier"
                )
            if any(
                shard.instance_digest != expected_digest
                for shard in self.unresolved_frontier
            ):
                raise _combinatorics_validation_error(
                    "every unresolved shard must bind the retained instance digest"
                )
        elif self.unresolved_frontier:
            raise _combinatorics_validation_error(
                "an exhaustive result cannot retain unresolved shards"
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        instance: GeneralizedExactCoverInstance,
        search_node_limit: int,
        status: ExactCoverSearchStatus,
        selected_row_ids: tuple[OpaqueLabel, ...] | None = None,
        item_multiplicities: tuple[ExactCoverItemMultiplicity, ...] | None = None,
        searched_node_count: int,
        unresolved_frontier: tuple[GeneralizedExactCoverShard, ...] = (),
        source_shard: GeneralizedExactCoverShard | None = None,
    ) -> Self:
        """Construct an admitted, kernel-established result without replay."""

        return cls.model_construct(
            instance=instance,
            search_node_limit=search_node_limit,
            status=status,
            source_shard=source_shard,
            selected_row_ids=selected_row_ids,
            item_multiplicities=item_multiplicities,
            searched_node_count=searched_node_count,
            unresolved_frontier=unresolved_frontier,
        )


class MinimumGeneralizedExactCoverRequest(StrictModel):
    """Minimize the number of selected rows in a generalized exact cover."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Compute the minimum cardinality of a row family covering every "
                "primary item exactly once and every secondary item at most once. "
                "The search-node limit bounds one deterministic pass; exhaustive "
                "search is required for EXACT or INFEASIBLE."
            )
        }
    )

    instance: GeneralizedExactCoverInstance = Field(
        description=(
            "Canonical generalized exact-cover instance whose rows are the only "
            "candidates; row IDs and item labels retain their source binding."
        )
    )
    search_node_limit: StrictInt = Field(
        default=100_000,
        ge=1,
        le=MAX_EXACT_COVER_SEARCH_NODES_PER_PASS,
        description=(
            "Maximum partial row families visited in this pass. A non-exhausted "
            "pass returns BOUNDED only after finding an attaining witness."
        ),
    )


class MinimumGeneralizedExactCoverResult(StrictModel):
    """Exact minimum, exhaustive infeasibility, or witness-backed bounds."""

    instance: GeneralizedExactCoverInstance
    status: MinimumExactCoverStatus
    selected_row_ids: tuple[OpaqueLabel, ...] | None = Field(
        default=None, max_length=MAX_EXACT_COVER_PRIMARY_ITEMS
    )
    item_multiplicities: tuple[ExactCoverItemMultiplicity, ...] | None = Field(
        default=None, max_length=MAX_EXACT_COVER_ITEMS
    )
    lower_bound: StrictInt = Field(ge=0, le=MAX_EXACT_COVER_PRIMARY_ITEMS)
    upper_bound: StrictInt | None = Field(
        default=None, ge=0, le=MAX_EXACT_COVER_PRIMARY_ITEMS
    )
    searched_node_count: StrictInt = Field(
        ge=1, le=MAX_EXACT_COVER_SEARCH_NODES_PER_PASS
    )

    @model_validator(mode="after")
    def bind_minimum_result(self) -> Self:
        if self.status == "INFEASIBLE":
            if (
                self.selected_row_ids is not None
                or self.item_multiplicities is not None
                or self.upper_bound is not None
            ):
                raise _combinatorics_validation_error(
                    "an infeasible minimum result cannot carry an upper bound witness"
                )
            return self
        if (
            self.selected_row_ids is None
            or self.item_multiplicities is None
            or self.upper_bound is None
        ):
            raise _combinatorics_validation_error(
                "an exact or bounded minimum result must carry an upper bound witness"
            )
        if self.selected_row_ids != tuple(sorted(set(self.selected_row_ids))):
            raise _combinatorics_validation_error(
                "minimum exact-cover selected row IDs must be sorted and unique"
            )
        declared_row_ids = {row.row_id for row in self.instance.rows}
        if any(row_id not in declared_row_ids for row_id in self.selected_row_ids):
            raise _combinatorics_validation_error(
                "minimum exact-cover selected rows must belong to the instance"
            )
        expected_axes = tuple(
            (item, "PRIMARY") for item in self.instance.primary_items
        ) + tuple((item, "SECONDARY") for item in self.instance.secondary_items)
        actual_axes = tuple(
            (entry.item_id, entry.kind) for entry in self.item_multiplicities
        )
        if actual_axes != expected_axes:
            raise _combinatorics_validation_error(
                "minimum exact-cover multiplicities must bind the instance item axis"
            )
        if any(
            entry.kind == "PRIMARY" and entry.multiplicity != 1
            for entry in self.item_multiplicities
        ):
            raise _combinatorics_validation_error(
                "an exact or bounded minimum must cover every primary item once"
            )
        if self.upper_bound != len(self.selected_row_ids):
            raise _combinatorics_validation_error(
                "minimum exact-cover upper bound must equal its witness cardinality"
            )
        if not self.lower_bound <= self.upper_bound:
            raise _combinatorics_validation_error(
                "minimum exact-cover bounds must be ordered"
            )
        if self.status == "EXACT" and self.lower_bound != self.upper_bound:
            raise _combinatorics_validation_error(
                "an exact minimum must have coincident objective bounds"
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        instance: GeneralizedExactCoverInstance,
        status: MinimumExactCoverStatus,
        selected_row_ids: tuple[OpaqueLabel, ...] | None = None,
        item_multiplicities: tuple[ExactCoverItemMultiplicity, ...] | None = None,
        lower_bound: int,
        upper_bound: int | None = None,
        searched_node_count: int,
    ) -> Self:
        """Construct a result after the minimum kernel established its claims."""

        return cls.model_construct(
            instance=instance,
            status=status,
            selected_row_ids=selected_row_ids,
            item_multiplicities=item_multiplicities,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            searched_node_count=searched_node_count,
        )


class GeneralizedExactCoverShardSplitRequest(StrictModel):
    instance: GeneralizedExactCoverInstance
    shard: GeneralizedExactCoverShard


class GeneralizedExactCoverShardSplitResult(StrictModel):
    source: GeneralizedExactCoverShardSplitRequest
    children: tuple[GeneralizedExactCoverShard, ...] = Field(
        max_length=MAX_EXACT_COVER_ROWS
    )
    exhausted: bool


class GeneralizedExactCoverShardResultsCombineRequest(StrictModel):
    instance: GeneralizedExactCoverInstance
    parent_shard: GeneralizedExactCoverShard
    child_results: tuple[GeneralizedExactCoverResult, ...] = Field(
        min_length=1, max_length=MAX_EXACT_COVER_ROWS
    )

    @model_validator(mode="after")
    def admit_rechecks(self) -> Self:
        if (
            sum(
                min(result.search_node_limit, result.searched_node_count)
                for result in self.child_results
            )
            > MAX_EXACT_COVER_SEARCH_NODES_PER_PASS
        ):
            raise _combinatorics_validation_error(
                "combined child rechecks exceed the exact-cover node bound"
            )
        return self


def _solve_generalized_exact_cover(
    instance: GeneralizedExactCoverInstance,
    search_node_limit: int,
    shard: GeneralizedExactCoverShard | None = None,
) -> GeneralizedExactCoverResult:
    """Run the kernel after its owner has admitted canonical inputs."""

    from jacobian.math.combinatorics._exact_cover_kernel import (
        ExhaustedSearch,
        UnresolvedFrontier,
        search_generalized_exact_cover,
    )

    digest = exact_cover_instance_digest(instance)
    if shard is not None and shard.instance_digest != digest:
        raise _exact_cover_domain_error(
            ("shard", "instance_digest"),
            "exact-cover shard digest must match the canonical instance",
        )
    rows_by_id = {row.row_id: index for index, row in enumerate(instance.rows)}
    try:
        fixed_rows = (
            tuple(rows_by_id[row_id] for row_id in shard.fixed_row_prefix)
            if shard is not None
            else ()
        )
    except KeyError as error:
        raise _exact_cover_domain_error(
            ("shard", "fixed_row_prefix"),
            "exact-cover shard fixed rows must belong to the canonical instance",
        ) from error
    try:
        search = search_generalized_exact_cover(instance, search_node_limit, fixed_rows)
    except ValueError as error:
        raise _exact_cover_domain_error(("instance",), str(error)) from error
    if isinstance(search, ExhaustedSearch):
        return GeneralizedExactCoverResult._from_kernel(
            instance=instance,
            search_node_limit=search_node_limit,
            status="NO_COVER",
            source_shard=shard,
            searched_node_count=search.visited_nodes,
        )
    if isinstance(search, UnresolvedFrontier):
        return GeneralizedExactCoverResult._from_kernel(
            instance=instance,
            search_node_limit=search_node_limit,
            status="UNKNOWN",
            source_shard=shard,
            searched_node_count=search.visited_nodes,
            unresolved_frontier=tuple(
                GeneralizedExactCoverShard(
                    instance_digest=digest,
                    fixed_row_prefix=tuple(
                        instance.rows[index].row_id for index in prefix
                    ),
                )
                for prefix in search.frontier_prefixes
            ),
        )

    selected_row_ids = tuple(
        sorted(instance.rows[index].row_id for index in search.selected_rows)
    )
    return GeneralizedExactCoverResult._from_kernel(
        instance=instance,
        search_node_limit=search_node_limit,
        status="FOUND",
        source_shard=shard,
        selected_row_ids=selected_row_ids,
        item_multiplicities=_expected_coverage(instance, selected_row_ids),
        searched_node_count=search.visited_nodes,
    )


def verify_generalized_exact_cover(claim: GeneralizedExactCoverResult) -> bool:
    """Check a FOUND claim's coverage relation against its retained instance.

    Verifies selected-row binding, primary exact coverage, secondary
    at-most-once coverage, and the reconstructed multiplicity profile
    without rerunning the search. Only FOUND claims are verifiable:
    NO_COVER and UNKNOWN are producer outcomes, not reusable claims, so
    they do not verify.
    """
    if claim.status != "FOUND":
        return False
    if claim.selected_row_ids is None or claim.item_multiplicities is None:
        return False
    try:
        expected = _expected_coverage(claim.instance, claim.selected_row_ids)
    except PydanticCustomError:
        return False
    return tuple(claim.item_multiplicities) == expected


def find_generalized_exact_cover(
    instance: GeneralizedExactCoverInstance,
    *,
    search_node_limit: int = MAX_EXACT_COVER_SEARCH_NODES_PER_PASS,
    shard: GeneralizedExactCoverShard | None = None,
) -> GeneralizedExactCoverResult:
    """Return one cover, exact nonexistence, or UNKNOWN for canonical values.

    This is the native Python boundary. Catalog and MCP request projection
    remains private to the publication module.
    """

    if not isinstance(instance, GeneralizedExactCoverInstance):
        raise OperationDomainValidationError(
            location=("instance",),
            code="combinatorics.exact_cover_instance",
            message="instance must be a GeneralizedExactCoverInstance value",
        )
    if type(search_node_limit) is not int:
        raise OperationDomainValidationError(
            location=("search_node_limit",),
            code="combinatorics.exact_cover_node_limit",
            message="search_node_limit must be an integer",
        )
    if not 1 <= search_node_limit <= MAX_EXACT_COVER_SEARCH_NODES_PER_PASS:
        raise OperationDomainValidationError(
            location=("search_node_limit",),
            code="combinatorics.exact_cover_node_limit",
            message=(
                "search_node_limit must be between 1 and "
                f"{MAX_EXACT_COVER_SEARCH_NODES_PER_PASS}"
            ),
        )
    # Price the widest item scan per visited node. Preserve the former
    # 256 items * 100000 nodes * 64 words envelope while allowing deeper,
    # cheap searches. Index and DFS storage stay below 134 million bits.
    work = (
        search_node_limit
        * len(instance.primary_items)
        * max(1, (max(len(instance.rows), len(instance.primary_items)) + 63) // 64)
    )
    if work > 256 * 100_000 * 64:
        raise OperationDomainValidationError(
            location=("search_node_limit",),
            code="combinatorics.exact_cover_work",
            message="item-scan word work exceeds the exact-cover envelope",
        )
    return _solve_generalized_exact_cover(instance, search_node_limit, shard)


def split_generalized_exact_cover_shard(
    request: GeneralizedExactCoverShardSplitRequest,
) -> GeneralizedExactCoverShardSplitResult:
    from jacobian.math.combinatorics._exact_cover_kernel import (
        split_exact_cover_prefix,
    )

    digest = exact_cover_instance_digest(request.instance)
    if request.shard.instance_digest != digest:
        raise _exact_cover_domain_error(
            ("shard", "instance_digest"),
            "exact-cover shard digest must match the canonical instance",
        )
    rows_by_id = {row.row_id: index for index, row in enumerate(request.instance.rows)}
    try:
        prefix = tuple(rows_by_id[row_id] for row_id in request.shard.fixed_row_prefix)
        children = split_exact_cover_prefix(request.instance, prefix)
    except (KeyError, ValueError) as error:
        raise _exact_cover_domain_error(
            ("shard", "fixed_row_prefix"), str(error)
        ) from error
    shards = tuple(
        GeneralizedExactCoverShard(
            instance_digest=digest,
            fixed_row_prefix=tuple(
                request.instance.rows[index].row_id for index in child
            ),
        )
        for child in children
    )
    return GeneralizedExactCoverShardSplitResult(
        source=request, children=shards, exhausted=not shards
    )


def combine_generalized_exact_cover_shard_results(
    request: GeneralizedExactCoverShardResultsCombineRequest,
) -> GeneralizedExactCoverResult:
    split = split_generalized_exact_cover_shard(
        GeneralizedExactCoverShardSplitRequest(
            instance=request.instance, shard=request.parent_shard
        )
    )
    expected = {shard.model_dump_json() for shard in split.children}
    actual = {
        result.source_shard.model_dump_json()
        for result in request.child_results
        if result.source_shard is not None
    }
    if actual != expected or len(actual) != len(request.child_results):
        raise _exact_cover_domain_error(
            ("child_results",),
            "combined results must cover each disjoint child shard exactly once",
        )
    confirmed = tuple(
        _solve_generalized_exact_cover(
            request.instance,
            min(result.search_node_limit, result.searched_node_count),
            result.source_shard,
        )
        for result in request.child_results
    )
    searched = sum(result.searched_node_count for result in confirmed)
    found = next(
        (result for result in confirmed if result.status == "FOUND"),
        None,
    )
    if found is not None:
        return GeneralizedExactCoverResult._from_kernel(
            instance=request.instance,
            search_node_limit=max(result.search_node_limit for result in confirmed),
            status="FOUND",
            source_shard=request.parent_shard,
            selected_row_ids=found.selected_row_ids,
            item_multiplicities=found.item_multiplicities,
            searched_node_count=searched,
        )
    if all(result.status == "NO_COVER" for result in confirmed):
        return GeneralizedExactCoverResult._from_kernel(
            instance=request.instance,
            search_node_limit=max(result.search_node_limit for result in confirmed),
            status="NO_COVER",
            source_shard=request.parent_shard,
            searched_node_count=searched,
        )
    frontier = tuple(
        shard for result in confirmed for shard in result.unresolved_frontier
    )
    return GeneralizedExactCoverResult._from_kernel(
        instance=request.instance,
        search_node_limit=max(result.search_node_limit for result in confirmed),
        status="UNKNOWN",
        source_shard=request.parent_shard,
        searched_node_count=searched,
        unresolved_frontier=frontier,
    )


def minimum_generalized_exact_cover(  # noqa: C901
    instance: GeneralizedExactCoverInstance,
    *,
    search_node_limit: int = MAX_EXACT_COVER_SEARCH_NODES_PER_PASS,
) -> MinimumGeneralizedExactCoverResult:
    """Minimize selected-row cardinality with honest exhaustive or bounded output."""

    execution = current_request_execution()
    if execution is None:
        with request_execution(time.monotonic()):
            return minimum_generalized_exact_cover(
                instance, search_node_limit=search_node_limit
            )
    deadline = execution.started_at + _MINIMUM_EXACT_COVER_WALL_SECONDS
    if execution.deadline is not None:
        deadline = min(deadline, execution.deadline)
    bind_request_deadline(deadline)
    request_checkpoint("before minimum exact-cover admission")

    if not isinstance(instance, GeneralizedExactCoverInstance):
        raise OperationDomainValidationError(
            location=("instance",),
            code="combinatorics.exact_cover_instance",
            message="instance must be a GeneralizedExactCoverInstance value",
        )
    if type(search_node_limit) is not int:
        raise OperationDomainValidationError(
            location=("search_node_limit",),
            code="combinatorics.exact_cover_node_limit",
            message="search_node_limit must be an integer",
        )
    if not 1 <= search_node_limit <= MAX_EXACT_COVER_SEARCH_NODES_PER_PASS:
        raise OperationDomainValidationError(
            location=("search_node_limit",),
            code="combinatorics.exact_cover_node_limit",
            message="search_node_limit must be within the exact-cover node bound",
        )
    primary_count = len(instance.primary_items)
    item_count = primary_count + len(instance.secondary_items)
    primary_items = frozenset(instance.primary_items)
    source_rows = instance.rows
    # Rows without a primary item cannot improve feasibility or a minimum
    # witness: selecting one covers no required item and can only add
    # secondary conflicts. Remove them before sizing the bitset search, while
    # retaining the source instance for the result and its coverage ledger.
    source_incidence_count = 0
    active_rows_list = []
    for row in source_rows:
        source_incidence_count += len(row.items)
        if primary_items.intersection(row.items):
            active_rows_list.append(row)
    active_rows = tuple(active_rows_list)
    primary_row_degrees = dict.fromkeys(instance.primary_items, 0)
    for row in active_rows:
        for row_item in row.items:
            if row_item in primary_items:
                primary_row_degrees[row_item] += 1
    # Row normalization traverses the complete source row axis twice: once to
    # compute incidence totals and retain active rows, then again when the
    # shortcut reconstructs coverage through _expected_coverage. Charge both
    # traversals so empty rows cannot evade admission via incidence counts.
    normalization_work = 2 * len(source_rows) + 4 * source_incidence_count
    # The shortcut still constructs the complete retained coverage ledger, so
    # charge both its item-axis scans and selected-row reconstruction before
    # returning an exact result.
    shortcut_work = normalization_work + 4 * item_count + 2 * source_incidence_count
    if shortcut_work > _MINIMUM_EXACT_COVER_WORK_LIMIT:
        raise OperationResourceAdmissionError(
            location=("search_node_limit",),
            code="combinatorics.minimum_exact_cover_work",
            message=(
                "minimum exact-cover shortcut recognition exceeds the admitted "
                "work envelope"
            ),
        )
    request_checkpoint("after minimum exact-cover row normalization")
    selected_row_ids: tuple[str, ...] | None = None
    if not primary_items:
        selected_row_ids = ()
    else:
        for row in active_rows:
            if len(row.items) >= primary_count and primary_items.issubset(row.items):
                # Rows are stored in canonical ID order, so the first one is the
                # canonical witness among all one-row covers.
                selected_row_ids = (row.row_id,)
                break
    if selected_row_ids is not None:
        request_checkpoint("after minimum exact-cover shortcut admission")
        upper_bound = len(selected_row_ids)
        result = MinimumGeneralizedExactCoverResult._from_kernel(
            instance=instance,
            status="EXACT",
            selected_row_ids=selected_row_ids,
            item_multiplicities=_expected_coverage(instance, selected_row_ids),
            lower_bound=upper_bound,
            upper_bound=upper_bound,
            searched_node_count=1,
        )
        request_checkpoint("after minimum exact-cover result construction")
        return result
    remaining_primary = set(instance.primary_items)
    remaining_rows = list(active_rows)
    forced_selected: list[ExactCoverRow] = []
    # Charge the forcing scan incrementally from the actual remaining rows
    # instead of a coarse `primary_count * source_incidence_count` product. A
    # shared-secondary instance can force one row per primary and empty the
    # remaining row axis after a couple of linear scans; the coarse product
    # rejected such cheaply executable carriers before examining the conflict.
    forcing_budget = _MINIMUM_EXACT_COVER_WORK_LIMIT - shortcut_work
    forcing_work = 0
    # Admit the forcing phase before executing it. Each iteration rescans the
    # remaining rows and their incidences, and every productive iteration
    # removes at least one primary and one row, so the phase is bounded by
    # ``min(primaries, rows + 1)`` scans of the surviving axes. The executed
    # charge below stays incremental and tighter; this is the sound
    # pre-execution gate that refuses before doing the mathematical work.
    forcing_scan_bound = min(len(remaining_primary), len(remaining_rows) + 1) * (
        4 * source_incidence_count + len(remaining_primary)
    )
    if forcing_scan_bound > forcing_budget:
        raise OperationResourceAdmissionError(
            location=("search_node_limit",),
            code="combinatorics.minimum_exact_cover_work",
            message=(
                "minimum exact-cover unit forcing exceeds the admitted work envelope"
            ),
        )
    while remaining_primary:
        request_checkpoint("during minimum exact-cover unit forcing")
        coverage: dict[str, list[ExactCoverRow]] = {
            item: [] for item in remaining_primary
        }
        iteration_incidences = 0
        for row_index, row in enumerate(remaining_rows):
            if row_index % 256 == 0:
                request_checkpoint("during minimum exact-cover unit forcing")
            iteration_incidences += len(row.items)
            for row_item in row.items:
                if row_item in coverage:
                    coverage[row_item].append(row)
        forcing_work += 4 * iteration_incidences + len(remaining_primary)
        if forcing_work > forcing_budget:
            raise OperationResourceAdmissionError(
                location=("search_node_limit",),
                code="combinatorics.minimum_exact_cover_work",
                message=(
                    "minimum exact-cover unit forcing exceeds the admitted work "
                    "envelope"
                ),
            )
        if any(not coverage[item] for item in remaining_primary):
            remaining_rows = []
            break
        # All rows that uniquely cover a residual primary must occur in
        # every completion. Apply the whole forced batch before branching.
        unit_ids = {rows[0].row_id for rows in coverage.values() if len(rows) == 1}
        if not unit_ids:
            break
        forced = [row for row in remaining_rows if row.row_id in unit_ids]
        selected_items = {item for row in forced for item in row.items}
        if len(selected_items) < sum(len(row.items) for row in forced):
            remaining_rows = []
            break
        forced_selected.extend(forced)
        remaining_primary.difference_update(selected_items)
        remaining_rows = [
            row for row in remaining_rows if selected_items.isdisjoint(row.items)
        ]
        request_checkpoint("during minimum exact-cover unit forcing")
    remaining_degrees = [0]
    if remaining_primary:
        # Build the residual degrees in one checkpointed incidence pass. The
        # previous per-primary row scan was O(primaries * rows) and could not
        # observe cancellation for millions of comparisons.
        residual_degree: dict[str, int] = dict.fromkeys(remaining_primary, 0)
        residual_incidences = 0
        for row_index, row in enumerate(remaining_rows):
            if row_index % 256 == 0:
                request_checkpoint("during minimum exact-cover residual degrees")
            residual_incidences += len(row.items)
            for item in row.items:
                if item in residual_degree:
                    residual_degree[item] += 1
        forcing_work += residual_incidences + len(remaining_primary)
        if shortcut_work + forcing_work > _MINIMUM_EXACT_COVER_WORK_LIMIT:
            raise OperationResourceAdmissionError(
                location=("search_node_limit",),
                code="combinatorics.minimum_exact_cover_work",
                message=(
                    "minimum exact-cover unit forcing exceeds the admitted work "
                    "envelope"
                ),
            )
        remaining_degrees = [residual_degree[item] for item in remaining_primary]
    remaining_min_degree = min(remaining_degrees, default=0)
    remaining_max_degree = max(remaining_degrees, default=0)
    if remaining_primary and remaining_min_degree == 0:
        result = MinimumGeneralizedExactCoverResult._from_kernel(
            instance=instance,
            status="INFEASIBLE",
            lower_bound=len(forced_selected),
            searched_node_count=1,
        )
        request_checkpoint("after minimum exact-cover result construction")
        return result
    if not remaining_primary:
        selected_ids = tuple(sorted(row.row_id for row in forced_selected))
        result = MinimumGeneralizedExactCoverResult._from_kernel(
            instance=instance,
            status="EXACT",
            selected_row_ids=selected_ids,
            item_multiplicities=_expected_coverage(instance, selected_ids),
            lower_bound=len(selected_ids),
            upper_bound=len(selected_ids),
            searched_node_count=1,
        )
        request_checkpoint("after minimum exact-cover result construction")
        return result
    secondary_rows: dict[str, int] = {}
    remaining_primary_count = len(remaining_primary)
    if remaining_rows:
        remaining_row_count = len(remaining_rows)
        covering_row_exists = any(
            remaining_primary <= set(row.items) for row in remaining_rows
        )
        # Index secondary incidences once so each secondary is evaluated in
        # linear time; the previous per-secondary membership scan was quadratic
        # and uncheckpointed, so a cancellation could not be observed for
        # hundreds of millions of comparisons.
        secondary_rows = dict.fromkeys(instance.secondary_items, 0)
        for row_index, row in enumerate(remaining_rows):
            if row_index % 256 == 0:
                request_checkpoint("during minimum exact-cover secondary presolve")
            for item in row.items:
                if item in secondary_rows:
                    secondary_rows[item] += 1
        for with_secondary in secondary_rows.values():
            if with_secondary == 0:
                continue
            without = remaining_row_count - with_secondary
            if with_secondary >= 2 and without == 0 and not covering_row_exists:
                result = MinimumGeneralizedExactCoverResult._from_kernel(
                    instance=instance,
                    status="INFEASIBLE",
                    lower_bound=len(forced_selected),
                    searched_node_count=1,
                )
                request_checkpoint("after minimum exact-cover result construction")
                return result
            # Every residual row containing this secondary with a covering row
            # present has no proven linear node bound, so the full ceiling is
            # retained.
    # Search exactly the residual rows whose degrees established admission.
    # The original instance stays attached to the result and its coverage.
    items = (*sorted(remaining_primary), *instance.secondary_items)
    item_index = {item: index for index, item in enumerate(items)}
    row_count = len(remaining_rows)
    mask_words = max(1, (max(row_count, remaining_primary_count) + 63) // 64)
    incidence_count = sum(len(row.items) for row in remaining_rows)
    index_work = (len(items) + row_count + incidence_count) * mask_words
    estimated_nodes = search_node_limit
    candidate_count = estimated_nodes * remaining_max_degree
    if remaining_primary_count <= 2:
        # The root lists at most min_degree rows. With two residual
        # primaries each child can list at most max_degree more.
        tree_edges = remaining_min_degree
        if remaining_primary_count == 2:
            tree_edges += remaining_min_degree * remaining_max_degree
        estimated_nodes = min(estimated_nodes, 1 + tree_edges)
        candidate_count = min(candidate_count, tree_edges)
    scan_work = estimated_nodes * remaining_primary_count * mask_words
    candidate_work = 2 * candidate_count * mask_words
    if (
        shortcut_work + forcing_work + index_work + scan_work + candidate_work
        > _MINIMUM_EXACT_COVER_WORK_LIMIT
    ):
        raise OperationResourceAdmissionError(
            location=("search_node_limit",),
            code="combinatorics.minimum_exact_cover_work",
            message=(
                "minimum exact-cover indexing and search work exceeds the admitted "
                "envelope"
            ),
        )
    item_rows = [0] * len(items)
    row_primary_masks: list[int] = []
    row_item_indices: list[tuple[int, ...]] = []
    maximum_primary_coverage = 0
    for row_index, row in enumerate(remaining_rows):
        indices = tuple(item_index[item] for item in row.items)
        row_item_indices.append(indices)
        primary_mask = 0
        for index in indices:
            item_rows[index] |= 1 << row_index
            if index < remaining_primary_count:
                primary_mask |= 1 << index
        row_primary_masks.append(primary_mask)
        maximum_primary_coverage = max(
            maximum_primary_coverage, primary_mask.bit_count()
        )
    row_conflicts = []
    for indices in row_item_indices:
        conflicts = 0
        for index in indices:
            conflicts |= item_rows[index]
        row_conflicts.append(conflicts)
    request_checkpoint("after minimum exact-cover admission")
    all_primary = (1 << remaining_primary_count) - 1
    all_rows = (1 << row_count) - 1
    forced_ids = tuple(row.row_id for row in forced_selected)
    root_lower_bound = (
        len(forced_ids)
        + (remaining_primary_count + maximum_primary_coverage - 1)
        // maximum_primary_coverage
    )
    stack: list[tuple[int, int, tuple[int, ...]]] = [(all_primary, all_rows, ())]
    incumbent: tuple[str, ...] | None = None
    visited = 0
    while stack and visited < search_node_limit:
        uncovered, available, selected_indices = stack.pop()
        visited += 1
        request_checkpoint("during minimum exact-cover search")
        if uncovered == 0:
            # All covers contain the same forced rows. Inserting those sorted
            # IDs preserves the order between equal-length residual witnesses.
            selected_ids = tuple(
                sorted(remaining_rows[index].row_id for index in selected_indices)
            )
            if incumbent is None or (len(selected_ids), selected_ids) < (
                len(incumbent),
                incumbent,
            ):
                incumbent = selected_ids
            continue
        # A partial family with fewer than the incumbent's rows can still tie
        # the incumbent. Prune only families that already have the incumbent's
        # cardinality: they cannot reach a cover of equal or smaller size while
        # primary items remain uncovered. Keeping the equal-size frontier is
        # necessary for the canonical lexicographic tie witness.
        if incumbent is not None and len(selected_indices) >= len(incumbent):
            continue
        chosen_rows = 0
        fewest = row_count + 1
        remaining = uncovered
        while remaining:
            bit = remaining & -remaining
            item_index_value = bit.bit_length() - 1
            candidates = item_rows[item_index_value] & available
            if candidates.bit_count() < fewest:
                fewest = candidates.bit_count()
                chosen_rows = candidates
            remaining ^= bit
        candidate_indices: list[int] = []
        while chosen_rows:
            bit = chosen_rows & -chosen_rows
            candidate_indices.append(bit.bit_length() - 1)
            chosen_rows ^= bit
        for row_index in reversed(candidate_indices):
            stack.append(
                (
                    uncovered & ~row_primary_masks[row_index],
                    available & ~row_conflicts[row_index],
                    (*selected_indices, row_index),
                )
            )
    exhausted = not stack
    if incumbent is None:
        if not exhausted:
            raise OperationResourceAdmissionError(
                location=("search_node_limit",),
                code="combinatorics.minimum_exact_cover.no_incumbent",
                message=(
                    "node limit was reached before finding a feasible upper-bound "
                    "witness; increase search_node_limit"
                ),
            )
        result = MinimumGeneralizedExactCoverResult._from_kernel(
            instance=instance,
            status="INFEASIBLE",
            lower_bound=root_lower_bound,
            searched_node_count=visited,
        )
        request_checkpoint("after minimum exact-cover result construction")
        return result
    selected_ids = tuple(sorted((*forced_ids, *incumbent)))
    upper_bound = len(selected_ids)
    result = MinimumGeneralizedExactCoverResult._from_kernel(
        instance=instance,
        status="EXACT" if exhausted else "BOUNDED",
        selected_row_ids=selected_ids,
        item_multiplicities=_expected_coverage(instance, selected_ids),
        lower_bound=upper_bound if exhausted else min(root_lower_bound, upper_bound),
        upper_bound=upper_bound,
        searched_node_count=visited,
    )
    request_checkpoint("after minimum exact-cover result construction")
    return result


__all__ = [
    "ExactCoverItemMultiplicity",
    "ExactCoverRow",
    "ExactCoverSearchStatus",
    "GeneralizedExactCoverInstance",
    "GeneralizedExactCoverResult",
    "GeneralizedExactCoverShard",
    "GeneralizedExactCoverShardResultsCombineRequest",
    "GeneralizedExactCoverShardSplitRequest",
    "GeneralizedExactCoverShardSplitResult",
    "MinimumExactCoverStatus",
    "MinimumGeneralizedExactCoverRequest",
    "MinimumGeneralizedExactCoverResult",
    "combine_generalized_exact_cover_shard_results",
    "exact_cover_instance_digest",
    "find_generalized_exact_cover",
    "minimum_generalized_exact_cover",
    "split_generalized_exact_cover_shard",
    "verify_generalized_exact_cover",
]
