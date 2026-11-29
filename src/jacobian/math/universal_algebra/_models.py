"""Typed bounded contracts for finite universal-algebra operations."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.math.universal_algebra._evaluation import _evaluate_term_unchecked
from jacobian.math.universal_algebra.values import (
    MAX_ARITY,
    MAX_CARRIER_SIZE,
    MAX_SIGNATURE_SIZE,
    FiniteAlgebra,
    FiniteAlgebraCarrierMap,
    FiniteAlgebraHomomorphism,
    FlatTerm,
    UniversalAlgebraAdmissionError,
    _homomorphism_kernel_and_image,
    _preservation_failure_at,
    _variable_support,
    require_term_for_algebra,
)

MAX_ENUMERATION_WORK = 1_000_000
CarrierBlock = Annotated[
    tuple[StrictInt, ...],
    Field(min_length=1, max_length=MAX_CARRIER_SIZE),
]


def _validation_error(code: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"universal_algebra.{code}", message)


def _partition_index(
    algebra: FiniteAlgebra, partition: tuple[CarrierBlock, ...]
) -> dict[int, int]:
    size = len(algebra.carrier)
    if not isinstance(partition, tuple) or not 1 <= len(partition) <= size:
        raise _validation_error(
            "partition_incomplete",
            "partition must contain between one block and the carrier size",
        )
    index: dict[int, int] = {}
    for block_id, block in enumerate(partition):
        if not isinstance(block, tuple) or not 1 <= len(block) <= size:
            raise _validation_error(
                "partition_block_size",
                "partition blocks must be nonempty bounded tuples",
            )
        for element in block:
            if type(element) is not int or not 0 <= element < size:
                raise _validation_error(
                    "partition_element_out_of_range",
                    "partition element out of carrier range",
                )
            if element in index:
                raise _validation_error(
                    "partition_blocks_overlap", "partition blocks must be disjoint"
                )
            index[element] = block_id
    if len(index) != size:
        raise _validation_error(
            "partition_incomplete", "partition blocks must exactly cover the carrier"
        )
    return index


def _congruence_work(algebra: FiniteAlgebra) -> int:
    size = len(algebra.carrier)
    return sum(
        size**symbol.arity * max(1, symbol.arity) * size
        for symbol in algebra.operations
    )


class EvaluateRequest(StrictModel):
    algebra: FiniteAlgebra
    term: FlatTerm
    assignment: tuple[int, ...] = Field(default=(), max_length=256)


class EvaluateResult(StrictModel):
    algebra: FiniteAlgebra
    term: FlatTerm
    assignment: tuple[int, ...] = Field(max_length=256)
    value: int = Field(ge=0)


class EquationProfileRequest(StrictModel):
    algebra: FiniteAlgebra
    left: FlatTerm
    right: FlatTerm
    variable_count: int = Field(ge=1, le=8, strict=True)


class EquationCounterexample(StrictModel):
    model_config = ConfigDict(revalidate_instances="always")
    assignment: tuple[StrictInt, ...] = Field(max_length=8)
    left_value: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE - 1)
    right_value: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE - 1)


class EquationProfileResult(StrictModel):
    model_config = ConfigDict(revalidate_instances="always")
    algebra: FiniteAlgebra
    left: FlatTerm
    right: FlatTerm
    variable_count: int = Field(ge=1, le=8, strict=True)
    status: Literal["HOLDS", "FAILS"]
    satisfying_count: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE**8)
    first_counterassignment: EquationCounterexample | None = None

    @model_validator(mode="after")
    def bind_status(self) -> Self:
        if (self.status == "FAILS") != (self.first_counterassignment is not None):
            raise _validation_error(
                "counterexample_status_mismatch",
                "FAILS must carry exactly one first counterassignment",
            )
        size = len(self.algebra.carrier)
        total = size**self.variable_count
        for term in (self.left, self.right):
            try:
                require_term_for_algebra(term, self.algebra)
            except UniversalAlgebraAdmissionError as exc:
                raise _validation_error(
                    "countermodel_result_term_signature", str(exc)
                ) from exc
            if term.variable_count > self.variable_count:
                raise _validation_error(
                    "countermodel_result_variable_count",
                    "equation variables must be covered by the assignment axis",
                )
        witness = self.first_counterassignment
        if witness is None:
            if self.satisfying_count != total:
                raise _validation_error(
                    "countermodel_result_holds_count",
                    "HOLDS must cover its complete assignment space",
                )
        else:
            self._check_counterexample(witness, size, total)
        return self

    def _check_counterexample(
        self, witness: EquationCounterexample, size: int, total: int
    ) -> None:
        if self.satisfying_count >= total:
            raise _validation_error(
                "countermodel_result_fails_count",
                "FAILS must leave an assignment unsatisfied",
            )
        if witness.left_value == witness.right_value:
            raise _validation_error(
                "countermodel_result_equal_values",
                "counterexample values must differ",
            )
        if len(witness.assignment) != self.variable_count:
            raise _validation_error(
                "countermodel_result_assignment_axis",
                "counterassignment must cover the declared axis",
            )
        if max(witness.left_value, witness.right_value) >= size:
            raise _validation_error(
                "countermodel_result_value_range",
                "counterexample values must belong to the carrier",
            )
        support = _variable_support(self.left, self.right)
        multiplicity = size ** (self.variable_count - len(support))
        if self.satisfying_count % multiplicity:
            raise _validation_error(
                "equation_count_multiplicity",
                "unused variable positions must contribute their full multiplicity",
            )
        if any(
            element != 0
            for i, element in enumerate(witness.assignment)
            if i not in support
        ):
            raise _validation_error(
                "counterexample_order",
                "the first counterassignment sets unused positions to zero",
            )
        rank = 0
        for element in witness.assignment:
            if not 0 <= element < size:
                raise _validation_error(
                    "countermodel_result_assignment_range",
                    "counterassignment must belong to the carrier",
                )
            rank = rank * size + element
        if rank > self.satisfying_count:
            raise _validation_error(
                "counterexample_order",
                "every assignment before the first counterexample must satisfy the equation",
            )
        assignment = dict(enumerate(witness.assignment))
        if (
            _evaluate_term_unchecked(self.algebra, self.left, assignment),
            _evaluate_term_unchecked(self.algebra, self.right, assignment),
        ) != (witness.left_value, witness.right_value):
            raise _validation_error(
                "counterexample_values",
                "counterexample values must evaluate from its assignment",
            )


class MagmaEquation(StrictModel):
    """One equation over a source-bound binary magma term language."""

    left: FlatTerm
    right: FlatTerm


class ImplicationCountermodelCheckRequest(StrictModel):
    """Check an explicit finite magma against premises and one target."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "The algebra must have exactly one binary operation. Terms use "
                "the algebra's operation index and variable axis; every assignment "
                "to the variables occurring in an equation is exhausted."
            )
        }
    )

    algebra: FiniteAlgebra = Field(
        description="A finite algebra with exactly one binary operation (a magma)."
    )
    premises: tuple[MagmaEquation, ...] = Field(
        max_length=16,
        description="Premise equations checked universally over this magma.",
    )
    target: MagmaEquation = Field(
        description="The target equation whose failure is sought after premise checks."
    )


class ImplicationCountermodelCheckResult(StrictModel):
    """Complete premise and target profiles for one explicit finite magma."""

    algebra: FiniteAlgebra
    premises: tuple[EquationProfileResult, ...] = Field(max_length=16)
    target: EquationProfileResult
    is_countermodel: bool

    @model_validator(mode="after")
    def bind_countermodel_status(self) -> Self:
        expected = all(profile.status == "HOLDS" for profile in self.premises) and (
            self.target.status == "FAILS"
        )
        if self.is_countermodel != expected:
            raise _validation_error(
                "countermodel_status_mismatch",
                "is_countermodel must mean all premises hold and the target fails",
            )
        if any(profile.algebra != self.algebra for profile in self.premises) or (
            self.target.algebra != self.algebra
        ):
            raise _validation_error(
                "countermodel_source_mismatch",
                "all equation profiles must retain the checked magma",
            )
        if len(self.algebra.operations) != 1 or self.algebra.operations[0].arity != 2:
            raise _validation_error(
                "countermodel_magma_signature",
                "a finite-magma countermodel result must retain exactly one binary operation",
            )
        for profile_index, profile in enumerate((*self.premises, self.target)):
            declared_variable_count = max(
                profile.left.variable_count, profile.right.variable_count
            )
            if profile.variable_count != declared_variable_count:
                raise _validation_error(
                    "countermodel_result_variable_count",
                    f"profile {profile_index} variable_count must match the declared variable axis",
                )
        return self


class SubalgebraRequest(StrictModel):
    algebra: FiniteAlgebra
    generators: tuple[int, ...] = Field(
        default=(),
        max_length=MAX_CARRIER_SIZE,
    )


class SubalgebraResult(StrictModel):
    algebra: FiniteAlgebra
    generators: tuple[int, ...]
    generated_carrier: tuple[int, ...]
    rounds: int = Field(ge=1)
    is_closed: bool


class CongruenceObstruction(StrictModel):
    """Typed operation witness for a failed congruence compatibility check."""

    kind: Literal["compatibility_violation"] = "compatibility_violation"
    operation: int = Field(ge=0, le=MAX_SIGNATURE_SIZE - 1)
    left_arguments: tuple[int, ...] = Field(max_length=MAX_ARITY)
    right_arguments: tuple[int, ...] = Field(max_length=MAX_ARITY)
    left_output: int = Field(ge=0, le=MAX_CARRIER_SIZE - 1)
    right_output: int = Field(ge=0, le=MAX_CARRIER_SIZE - 1)


class HomomorphismProfileRequest(StrictModel):
    """Check one total finite-algebra carrier map for operation preservation."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Check a complete carrier map between finite algebras with exactly "
                "matching ordered operation identifiers and arities. Every source "
                "operation-table cell is checked; the retained-map result is "
                "admitted by the complete table-cell work bound."
            )
        }
    )

    carrier_map: FiniteAlgebraCarrierMap = Field(
        description=(
            "Total source-to-target carrier map. Source and target signatures must "
            "match exactly; carrier sizes may differ."
        )
    )


class HomomorphismObstruction(StrictModel):
    """The first exact operation-preservation failure in canonical scan order."""

    model_config = ConfigDict(revalidate_instances="always")

    operation: StrictInt = Field(ge=0, le=MAX_SIGNATURE_SIZE - 1)
    operation_id: str = Field(min_length=1, max_length=64)
    source_arguments: tuple[StrictInt, ...] = Field(max_length=MAX_ARITY)
    target_arguments: tuple[StrictInt, ...] = Field(max_length=MAX_ARITY)
    source_output: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE - 1)
    mapped_source_output: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE - 1)
    target_output: StrictInt = Field(ge=0, le=MAX_CARRIER_SIZE - 1)


class HomomorphismProfileResult(StrictModel):
    """A checked homomorphism or the first exact preservation obstruction.

    The positive branch carries a reusable :class:`FiniteAlgebraHomomorphism`;
    the negative branch retains the supplied carrier map. Parsing checks only
    branch shape, fibers, and image against the mapping. The admitted
    producer establishes preservation and the first obstruction.
    """

    status: Literal["HOMOMORPHISM", "NOT_A_HOMOMORPHISM"]
    homomorphism: FiniteAlgebraHomomorphism | None = None
    carrier_map: FiniteAlgebraCarrierMap | None = None
    kernel_partition: tuple[CarrierBlock, ...] = Field(
        default=(), max_length=MAX_CARRIER_SIZE
    )
    image: tuple[int, ...] = Field(default=(), max_length=MAX_CARRIER_SIZE)
    injective: bool | None = None
    surjective: bool | None = None
    isomorphism: bool | None = None
    obstruction: HomomorphismObstruction | None = None

    @model_validator(mode="after")
    def require_structural_profile(self) -> Self:
        if self.status == "HOMOMORPHISM":
            if self.homomorphism is None:
                raise _validation_error(
                    "positive_missing_homomorphism",
                    "HOMOMORPHISM must carry a checked homomorphism",
                )
            if self.carrier_map is not None or self.obstruction is not None:
                raise _validation_error(
                    "positive_failed_data",
                    "HOMOMORPHISM cannot carry a failed map or obstruction",
                )
            if None in (self.injective, self.surjective, self.isomorphism):
                raise _validation_error(
                    "positive_flags_missing",
                    "HOMOMORPHISM must carry all map-property flags",
                )
            fibers, image = _homomorphism_kernel_and_image(self.homomorphism.mapping)
            if self.kernel_partition != fibers or self.image != image:
                raise _validation_error(
                    "homomorphism_fibers",
                    "kernel and image must describe the supplied map",
                )
            if self.injective != (
                len(image) == len(self.homomorphism.source.carrier)
            ) or self.surjective != (
                len(image) == len(self.homomorphism.target.carrier)
            ):
                raise _validation_error(
                    "homomorphism_flags",
                    "injectivity and surjectivity must agree with the image size",
                )
            if self.isomorphism is not (self.injective and self.surjective):
                raise _validation_error(
                    "isomorphism_flags_mismatch",
                    "isomorphism must agree with injective and surjective",
                )
            return self

        if self.carrier_map is None or self.obstruction is None:
            raise _validation_error(
                "negative_data_missing",
                "NOT_A_HOMOMORPHISM must retain the carrier map and obstruction",
            )
        if self.homomorphism is not None:
            raise _validation_error(
                "negative_has_homomorphism",
                "NOT_A_HOMOMORPHISM cannot carry a homomorphism",
            )
        if (
            self.kernel_partition
            or self.image
            or any(
                flag is not None
                for flag in (self.injective, self.surjective, self.isomorphism)
            )
        ):
            raise _validation_error(
                "negative_positive_data",
                "NOT_A_HOMOMORPHISM cannot carry positive map-property data",
            )
        witness = self.obstruction
        source = self.carrier_map.source
        if witness.operation >= len(source.operations):
            raise _validation_error(
                "homomorphism_obstruction",
                "obstruction operation is outside the signature",
            )
        symbol = source.operations[witness.operation]
        if (
            symbol.operation_id != witness.operation_id
            or len(witness.source_arguments) != symbol.arity
            or any(not 0 <= x < len(source.carrier) for x in witness.source_arguments)
        ):
            raise _validation_error(
                "homomorphism_obstruction",
                "obstruction must identify a source table cell",
            )
        failure = _preservation_failure_at(
            self.carrier_map, witness.operation, witness.source_arguments
        )
        if failure is None or (
            failure.target_arguments,
            failure.source_output,
            failure.mapped_source_output,
            failure.target_output,
        ) != (
            witness.target_arguments,
            witness.source_output,
            witness.mapped_source_output,
            witness.target_output,
        ):
            raise _validation_error(
                "homomorphism_obstruction",
                "obstruction must describe the failure at its source table cell",
            )
        return self


class _PartitionRequest(StrictModel):
    algebra: FiniteAlgebra
    partition: tuple[CarrierBlock, ...] = Field(
        min_length=1,
        max_length=MAX_CARRIER_SIZE,
    )

    @model_validator(mode="after")
    def require_complete_partition(self) -> Self:
        _partition_index(self.algebra, self.partition)
        return self


class CongruenceRequest(_PartitionRequest):
    """Check one complete carrier partition for operation compatibility."""


class CongruenceResult(StrictModel):
    algebra: FiniteAlgebra
    partition: tuple[CarrierBlock, ...]
    is_congruence: bool
    obstruction: CongruenceObstruction | None = None

    @model_validator(mode="after")
    def bind_obstruction(self) -> Self:
        _partition_index(self.algebra, self.partition)
        if self.is_congruence:
            if self.obstruction is not None:
                raise _validation_error(
                    "congruence_has_obstruction",
                    "a congruence result cannot carry obstruction data",
                )
            return self
        if self.obstruction is None:
            raise _validation_error(
                "noncongruence_missing_obstruction",
                "a noncongruence result must identify its obstruction",
            )
        return self


class QuotientRequest(_PartitionRequest):
    """Construct ``A/theta`` for an admitted congruence partition."""


__all__ = [
    "MAX_COUNTERMODEL_ORDER",
    "MAX_COUNTERMODEL_TABLES",
    "CongruenceObstruction",
    "CongruenceRequest",
    "CongruenceResult",
    "CountermodelFindRequest",
    "CountermodelFindResult",
    "CountermodelFindStatus",
    "CountermodelFindStopReason",
    "EquationCounterexample",
    "EquationProfileRequest",
    "EquationProfileResult",
    "EvaluateRequest",
    "EvaluateResult",
    "HomomorphismObstruction",
    "HomomorphismProfileRequest",
    "HomomorphismProfileResult",
    "ImplicationCountermodelCheckRequest",
    "ImplicationCountermodelCheckResult",
    "MagmaEquation",
    "QuotientRequest",
    "SubalgebraRequest",
    "SubalgebraResult",
]


MAX_COUNTERMODEL_ORDER = 4
MAX_COUNTERMODEL_TABLES = 500_000
MAX_COUNTERMODEL_PREMISES = 16
MAX_COUNTERMODEL_SEARCH_WORK = 50_000_000

CountermodelFindStatus = Literal["FOUND", "EXHAUSTED_UP_TO_BOUND", "UNKNOWN"]

CountermodelFindStopReason = Literal["TABLE_BUDGET_EXHAUSTED"]


class CountermodelFindRequest(StrictModel):
    """Find a finite-magma countermodel by bounded table search.

    Carrier orders from ``min_order`` through ``max_order`` are enumerated
    in increasing order; within one order, tables enumerate row-major with
    cell values ascending, so the all-zero table comes first.  At most
    ``table_budget`` tables are checked before reporting UNKNOWN.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Bounded countermodel search over finite magma tables. "
                "Orders enumerate increasingly; tables enumerate row-major "
                "with ascending cell values. A negative conclusion follows "
                "only from completed search within the declared orders. "
                "Admission also limits table_budget times the complete "
                "assignment-evaluation work (sum over distinct premises and "
                "target of order^variables * term-node-count at each searched "
                "order) to 50,000,000; requests beyond this aggregate envelope "
                "are rejected."
            )
        }
    )

    premises: tuple[MagmaEquation, ...] = Field(
        default=(),
        max_length=MAX_COUNTERMODEL_PREMISES,
        description="Premise equations; all must hold in a countermodel.",
    )
    target: MagmaEquation = Field(
        description="The target equation a countermodel refutes.",
    )
    min_order: int = Field(
        ge=1,
        le=MAX_COUNTERMODEL_ORDER,
        description="Smallest carrier order searched.",
    )
    max_order: int = Field(
        ge=1,
        le=MAX_COUNTERMODEL_ORDER,
        description="Largest carrier order searched.",
    )
    table_budget: int = Field(
        ge=1,
        le=MAX_COUNTERMODEL_TABLES,
        description="Check at most this many tables before reporting UNKNOWN.",
    )

    @model_validator(mode="after")
    def require_order_range(self) -> Self:
        if self.min_order > self.max_order:
            raise _validation_error(
                "countermodel_find_order_range",
                "min_order must not exceed max_order",
            )
        return self


class CountermodelFindResult(StrictModel):
    """A bounded countermodel-search outcome with its exhaustion receipt.

    - ``FOUND``: ``order`` and ``certificate`` carry the first enumerated
      countermodel; ``orders_complete`` holds every smaller searched order
      fully examined, so the witness is minimal within the declared range.
    - ``EXHAUSTED_UP_TO_BOUND``: every labeled table of every
      declared order was examined; ``tables_examined == total_tables``.
      This is a finite bounded conclusion only, never a proof that the
      implication holds in all magmas.
    - ``UNKNOWN``: ``stop_reason`` records the spent table budget;
      ``current_order`` is the order under search when it ran out.

    ``total_tables`` is the exact admitted table count: ``n^(n^2)`` per
    order.
    """

    premises: tuple[MagmaEquation, ...] = Field(
        default=(), max_length=MAX_COUNTERMODEL_PREMISES
    )
    target: MagmaEquation
    min_order: int = Field(ge=1, le=MAX_COUNTERMODEL_ORDER)
    max_order: int = Field(ge=1, le=MAX_COUNTERMODEL_ORDER)
    table_budget: int = Field(ge=1, le=MAX_COUNTERMODEL_TABLES)
    status: CountermodelFindStatus
    orders_complete: tuple[int, ...] = Field(
        default=(), max_length=MAX_COUNTERMODEL_ORDER
    )
    order: int | None = None
    certificate: ImplicationCountermodelCheckResult | None = None
    tables_examined: int = Field(default=0, ge=0)
    total_tables: int = Field(default=0, ge=0)
    current_order: int | None = None
    stop_reason: CountermodelFindStopReason | None = None

    @model_validator(mode="after")
    def require_find_payload(self) -> Self:
        _require_find_receipt_common(self)
        if self.status == "UNKNOWN":
            if self.stop_reason is None:
                raise _validation_error(
                    "countermodel_find_reason_payload",
                    "an unknown search carries its stop reason",
                )
            if self.order is not None or self.certificate is not None:
                raise _validation_error(
                    "countermodel_find_unknown_witness",
                    "an unknown search carries no order or certificate",
                )
            if self.current_order is None:
                raise _validation_error(
                    "countermodel_find_current_order",
                    "an unknown search carries its current order",
                )
            _require_unknown_receipt(self)
            return self
        if self.stop_reason is not None or self.current_order is not None:
            raise _validation_error(
                "countermodel_find_decided_payload",
                "a decided search carries no stop reason or current order",
            )
        if self.status == "FOUND":
            if self.order is None or self.certificate is None:
                raise _validation_error(
                    "countermodel_find_found_payload",
                    "a found search carries its order and certificate",
                )
            self._require_found_certificate(self.order, self.certificate)
            _require_found_receipt(self, self.order, self.certificate)
            return self
        if self.order is not None or self.certificate is not None:
            raise _validation_error(
                "countermodel_find_exhausted_payload",
                "an exhausted search carries no order or certificate",
            )
        _require_exhaustion_receipt(self)
        return self

    def _require_found_certificate(
        self, order: int, certificate: ImplicationCountermodelCheckResult
    ) -> None:
        if not certificate.is_countermodel:
            raise _validation_error(
                "countermodel_find_certificate_status",
                "the certificate must establish a countermodel",
            )
        if len(certificate.algebra.carrier) != order:
            raise _validation_error(
                "countermodel_find_certificate_order",
                "the certificate carrier must match the found order",
            )
        if not self.min_order <= order <= self.max_order:
            raise _validation_error(
                "countermodel_find_certificate_order_range",
                "the found order must lie in the declared search range",
            )
        unique_premises = _deduplicate_premises(self.premises)
        profiles = certificate.premises
        if len(profiles) != len(unique_premises) or any(
            (profile.left, profile.right) != (premise.left, premise.right)
            for profile, premise in zip(profiles, unique_premises, strict=True)
        ):
            raise _validation_error(
                "countermodel_find_certificate_premises",
                "the found certificate must check the declared premise equations",
            )
        if (certificate.target.left, certificate.target.right) != (
            self.target.left,
            self.target.right,
        ):
            raise _validation_error(
                "countermodel_find_certificate_target",
                "the found certificate must check the declared target equation",
            )


def _deduplicate_premises(
    premises: tuple[MagmaEquation, ...],
) -> tuple[MagmaEquation, ...]:
    """Retain the first occurrence of each premise equation."""

    unique: list[MagmaEquation] = []
    for premise in premises:
        if premise not in unique:
            unique.append(premise)
    return tuple(unique)


def _countermodel_table_total(min_order: int, max_order: int) -> int:
    """Return the exact admitted table count across the declared orders.

    Every order contributes ``n^(n^2)`` tables.
    """

    return sum(order ** (order * order) for order in range(min_order, max_order + 1))


def _require_find_receipt_common(result: CountermodelFindResult) -> None:
    if result.min_order > result.max_order:
        raise _validation_error(
            "countermodel_find_order_range",
            "min_order must not exceed max_order",
        )
    expected_total = _countermodel_table_total(result.min_order, result.max_order)
    if result.total_tables != expected_total:
        raise _validation_error(
            "countermodel_find_total_tables_scope",
            "total_tables must equal the exact table count in the declared range",
        )
    if not 0 <= result.tables_examined <= min(result.total_tables, result.table_budget):
        raise _validation_error(
            "countermodel_find_examined_bounds",
            "examined tables must lie within the total and declared budget",
        )
    if list(result.orders_complete) != sorted(result.orders_complete) or len(
        set(result.orders_complete)
    ) != len(result.orders_complete):
        raise _validation_error(
            "countermodel_find_orders_complete",
            "completed orders are distinct and increasing",
        )


def _require_found_receipt(
    result: CountermodelFindResult,
    order: int,
    certificate: ImplicationCountermodelCheckResult,
) -> None:
    if result.orders_complete != tuple(range(result.min_order, order)):
        raise _validation_error(
            "countermodel_find_minimality_receipt",
            "every smaller searched order was completely examined",
        )
    # product(range(n), repeat=n*n) enumerates the row-major table as a
    # base-n integer. Its first table has index zero and costs one examination.
    rank = 0
    for cell in certificate.algebra.tables[0]:
        rank = order * rank + cell
    before_order = _countermodel_table_total(result.min_order, order - 1)
    if result.tables_examined != before_order + rank + 1:
        raise _validation_error(
            "countermodel_find_found_examined_scope",
            "the examined count must identify the retained table in enumeration order",
        )


def _require_exhaustion_receipt(result: CountermodelFindResult) -> None:
    if result.orders_complete != tuple(range(result.min_order, result.max_order + 1)):
        raise _validation_error(
            "countermodel_find_exhaustion_orders",
            "an exhausted search completed every declared order",
        )
    if result.tables_examined != result.total_tables:
        raise _validation_error(
            "countermodel_find_exhaustion_receipt",
            "an exhausted search examined every table",
        )
    if result.total_tables > result.table_budget:
        raise _validation_error(
            "countermodel_find_exhaustion_budget",
            "an exhausted search fit its table budget",
        )


def _require_unknown_receipt(result: CountermodelFindResult) -> None:
    if result.tables_examined != result.table_budget:
        raise _validation_error(
            "countermodel_find_budget_receipt",
            "a budget-exhausted search spent its full budget",
        )
    if result.total_tables <= result.table_budget:
        raise _validation_error(
            "countermodel_find_budget_scope",
            "a budget-exhausted search left tables unexamined",
        )
    if result.current_order is None or not (
        result.min_order <= result.current_order <= result.max_order
    ):
        raise _validation_error(
            "countermodel_find_current_order_range",
            "the current order lies within the declared search range",
        )
    if result.orders_complete != tuple(range(result.min_order, result.current_order)):
        raise _validation_error(
            "countermodel_find_unknown_orders",
            "unknown search receipts list exactly the completed prefix",
        )
    prior_tables = _countermodel_table_total(result.min_order, result.current_order - 1)
    current_tables = result.current_order ** (
        result.current_order * result.current_order
    )
    if not prior_tables <= result.tables_examined < prior_tables + current_tables:
        raise _validation_error(
            "countermodel_find_unknown_examined_scope",
            "the examined count locates the search inside current_order",
        )
