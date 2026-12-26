"""CSS orthogonality and conversion against independent binary enumeration."""

from __future__ import annotations

import json
from collections.abc import Iterator
from itertools import combinations, product

import pytest

from jacobian.math.quantum import (
    CheckSpaceValue,
    PhaseFreeQubitPauli,
    QubitRegister,
    css_check_space,
    css_exact_distance,
    css_logical_pauli_frame,
)
from jacobian.math.quantum._models import (
    CSSNonOrthogonalWitness,
    PauliFamilyCommutationRequest,
    PauliFamilyEntry,
)


def _span(rows: tuple[tuple[int, ...], ...], width: int) -> set[tuple[int, ...]]:
    """Enumerate the source row span independently of the kernel RREF."""
    return {
        tuple(
            sum(
                coefficient * row[column]
                for coefficient, row in zip(mask, rows, strict=True)
            )
            % 2
            for column in range(width)
        )
        for mask in product((0, 1), repeat=len(rows))
    }


def _subsets(
    rows: tuple[tuple[int, ...], ...],
) -> Iterator[tuple[tuple[int, ...], ...]]:
    for size in range(len(rows) + 1):
        yield from combinations(rows, size)


type Bits = tuple[int, ...]


def _dot(left: Bits, right: Bits) -> int:
    return sum(a * b for a, b in zip(left, right, strict=True)) % 2


def _check_sector(
    vectors: tuple[Bits, ...],
    checks: tuple[Bits, ...],
    stabilizers: set[Bits],
    logical_basis: tuple[Bits, ...],
    distance: int | None,
    representative: Bits | None,
) -> None:
    normalizer = {v for v in vectors if all(not _dot(v, check) for check in checks)}
    # Spanning the normalizer together with S and having exactly log2(|N/S|)
    # vectors proves that these representatives form a quotient basis.
    assert len(normalizer) == len(stabilizers) * (1 << len(logical_basis))
    assert _span((*stabilizers, *logical_basis), len(vectors[0])) == normalizer
    candidates = normalizer - stabilizers
    if not candidates:
        assert distance is None and representative is None
        return
    minimum = min(
        candidates, key=lambda v: (sum(v), tuple(i for i, bit in enumerate(v) if bit))
    )
    assert (distance, representative) == (sum(minimum), minimum)


@pytest.mark.parametrize("n", (1, 2))
def test_all_binary_check_families_match_independent_css_oracle(n: int) -> None:
    rows = tuple(product((0, 1), repeat=n))
    register = QubitRegister(qubit_ids=tuple(f"q{i}" for i in range(n)))
    for x_checks, z_checks in product(_subsets(rows), repeat=2):
        result = css_check_space(register, x_checks, z_checks)
        if any(_dot(x, z) for x in x_checks for z in z_checks):
            assert result.css_check_space is None
            witness = result.witness
            assert witness is not None
            assert witness.qubit_register == register
            assert witness.x_bits == x_checks[witness.x_row]
            assert witness.z_bits == z_checks[witness.z_row]
            assert _dot(witness.x_bits, witness.z_bits) == 1
            continue
        assert result.witness is None
        css = result.css_check_space
        assert css is not None and css.qubit_register == register
        xs, zs = _span(x_checks, n), _span(z_checks, n)
        assert _span(tuple(row.x_bits for row in css.x_check_basis), n) == xs
        assert _span(tuple(row.z_bits for row in css.z_check_basis), n) == zs
        combined = tuple((*row.x_bits, *row.z_bits) for row in css.check_space.basis)
        assert _span(combined, 2 * n) == {(*x, *z) for x in xs for z in zs}

        frame = css_logical_pauli_frame(css)
        distance = css_exact_distance(css)
        assert frame.css_check_space == distance.css_check_space == css
        assert frame.logical_qubits == distance.logical_qubits
        xl = tuple(row.x_bits for row in frame.x_logical_basis)
        zl = tuple(row.z_bits for row in frame.z_logical_basis)
        assert len(xl) == len(zl) == frame.logical_qubits
        _check_sector(
            rows,
            z_checks,
            xs,
            xl,
            distance.x_distance,
            None
            if distance.x_representative is None
            else distance.x_representative.x_bits,
        )
        _check_sector(
            rows,
            x_checks,
            zs,
            zl,
            distance.z_distance,
            None
            if distance.z_representative is None
            else distance.z_representative.z_bits,
        )
        assert all(
            _dot(x, z) == int(i == j)
            for i, x in enumerate(xl)
            for j, z in enumerate(zl)
        )


def test_css_distance_search_envelope_admits_nineteen_and_rejects_twenty() -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError

    for n, x_rank, z_rank, expect_distance in ((19, 9, 9, True), (20, 10, 9, False)):
        register = QubitRegister(qubit_ids=tuple(f"q{i}" for i in range(n)))
        x_checks = tuple(tuple(int(i == j) for i in range(n)) for j in range(x_rank))
        z_checks = tuple(
            tuple(int(i == j) for i in range(n)) for j in range(x_rank, x_rank + z_rank)
        )
        css = css_check_space(register, x_checks, z_checks).css_check_space
        assert css is not None
        if expect_distance:
            result = css_exact_distance(css)
            assert result.logical_qubits == 1
            assert result.x_distance == result.z_distance == 1
        else:
            with pytest.raises(OperationResourceAdmissionError) as error:
                css_exact_distance(css)
            assert (
                error.value.errors()[0]["type"]
                == "quantum.stabilizer.css.distance.search_over_envelope"
            )


def test_css_distance_keeps_asymmetric_x_and_z_conventions() -> None:
    register = QubitRegister(qubit_ids=("q0", "q1", "q2"))
    result = css_check_space(
        register,
        ((1, 1, 0), (0, 1, 1)),
        (),
    )
    assert result.css_check_space is not None
    distance = css_exact_distance(result.css_check_space)
    assert distance.x_distance == 1
    assert distance.z_distance == 3
    assert distance.x_representative is not None
    assert distance.z_representative is not None
    assert distance.x_representative.x_bits == (1, 0, 0)
    assert distance.z_representative.z_bits == (1, 1, 1)


def test_logical_frame_rejects_forged_register_role_and_combined_space() -> None:
    from jacobian.catalog.models import OperationDomainValidationError
    from jacobian.math.quantum import (
        CheckSpaceValue,
        CSSCheckSpaceValue,
        PhaseFreeQubitPauli,
        css_logical_pauli_frame,
    )

    register = QubitRegister(qubit_ids=("q",))
    foreign = QubitRegister(qubit_ids=("other",))
    x = PhaseFreeQubitPauli(register=register, x_bits=(1,), z_bits=(0,))
    z = PhaseFreeQubitPauli(register=register, x_bits=(0,), z_bits=(1,))
    empty = CheckSpaceValue(register=register, basis=())
    bad_values = (
        CSSCheckSpaceValue.model_construct(
            qubit_register=register,
            x_check_basis=(
                PhaseFreeQubitPauli(register=foreign, x_bits=(1,), z_bits=(0,)),
            ),
            z_check_basis=(),
            check_space=CheckSpaceValue(register=register, basis=(x,)),
        ),
        CSSCheckSpaceValue.model_construct(
            qubit_register=register,
            x_check_basis=(z,),
            z_check_basis=(),
            check_space=CheckSpaceValue(register=register, basis=(z,)),
        ),
        CSSCheckSpaceValue.model_construct(
            qubit_register=register,
            x_check_basis=(x,),
            z_check_basis=(),
            check_space=empty,
        ),
    )
    for bad_value in bad_values:
        with pytest.raises(OperationDomainValidationError):
            css_logical_pauli_frame(bad_value)


def test_logical_frame_rejects_constructed_combined_check_space() -> None:
    from jacobian.catalog.models import OperationDomainValidationError
    from jacobian.math.quantum import (
        CheckSpaceValue,
        CSSCheckSpaceValue,
        css_logical_pauli_frame,
    )

    register = QubitRegister(qubit_ids=("q",))
    with pytest.raises(OperationDomainValidationError):
        css_logical_pauli_frame(
            CSSCheckSpaceValue.model_construct(
                qubit_register=register,
                x_check_basis=(),
                z_check_basis=(),
                check_space=CheckSpaceValue.model_construct(),
            )
        )


def test_css_and_logical_frame_accept_register_and_row_envelopes() -> None:
    register = QubitRegister(qubit_ids=tuple(f"q{i}" for i in range(32)))
    checks = tuple(tuple(int(i == j) for i in range(32)) for j in range(32))
    css = css_check_space(register, checks, ()).css_check_space
    assert css is not None
    frame = css_logical_pauli_frame(css)
    assert frame.logical_qubits == 0
    assert len(frame.css_check_space.check_space.basis) == 32

    one_qubit = QubitRegister(qubit_ids=("q",))
    at_row_limit = css_check_space(one_qubit, ((0,),) * 64, ())
    assert at_row_limit.css_check_space is not None
    assert len(at_row_limit.css_check_space.x_check_basis) == 0


def test_witness_deserialization_stays_structural_after_kernel_admission() -> None:
    register = QubitRegister(qubit_ids=("a", "b"))
    witness = css_check_space(register, ((1, 0),), ((1, 1),)).witness
    assert witness is not None
    # The kernel established the odd pairing once while selecting the
    # obstruction, and the retained rows carry that exact witness.
    assert sum(x * z for x, z in zip(witness.x_bits, witness.z_bits, strict=True)) % 2
    dumped = witness.model_dump(by_alias=True)
    flipped = {**dumped, "z_bits": [bit ^ 1 for bit in dumped["z_bits"]]}
    assert (
        sum(x * z for x, z in zip(flipped["x_bits"], flipped["z_bits"], strict=True))
        % 2
        == 0
    )
    # Transport must not recompute the GF(2) inner product: a structurally
    # valid row pair deserializes without a mathematical replay.
    decoded = CSSNonOrthogonalWitness.model_validate(flipped)
    assert decoded.x_bits == witness.x_bits
    assert decoded.z_bits == tuple(flipped["z_bits"])


def test_witness_retains_its_ordered_register_context() -> None:
    first = css_check_space(
        QubitRegister(qubit_ids=("q0", "q1")), ((1, 0),), ((1, 1),)
    ).witness
    second = css_check_space(
        QubitRegister(qubit_ids=("q1", "q0")), ((1, 0),), ((1, 1),)
    ).witness
    assert first is not None and second is not None
    assert first.qubit_register == QubitRegister(qubit_ids=("q0", "q1"))
    first_json = first.model_dump(mode="json", by_alias=True)
    assert first_json != second.model_dump(mode="json", by_alias=True)
    restored = CSSNonOrthogonalWitness.model_validate_json(json.dumps(first_json))
    assert restored == first
    # Persisted coordinates map back onto the ordered qubit IDs.
    assert restored.qubit_register.qubit_ids[0] == "q0"
    assert restored.x_bits[0] == 1


def test_result_validators_stay_structural_after_kernel_admission() -> None:
    """Transport validation must not replay kernel-established mathematics.

    The commutation form, the zero-syndrome summary, the GF(2) error
    difference, and the minimum distance are each established once by their
    producer. Re-deriving them here would rescan the relation on every
    construction and JSON round trip, and would reject a value a consumer
    legitimately received.
    """
    from jacobian.math.quantum._models import (
        PauliFamilyCommutationResult,
        StabilizerErrorEquivalenceResult,
        StabilizerSyndromeResult,
    )

    register = QubitRegister(qubit_ids=("a",))
    basis = (PhaseFreeQubitPauli(register=register, x_bits=(1,), z_bits=(0,)),)
    space = CheckSpaceValue(register=register, basis=basis)
    source = PauliFamilyCommutationRequest(
        family=(PauliFamilyEntry(pauli_id="x", pauli=basis[0]),)
    )

    # A structurally valid but mathematically-forged payload now round-trips:
    # the consumer that relies on the relation must check it itself.
    forged = {
        "source": source.model_dump(mode="json"),
        "commutation_matrix": [[1]],
    }
    decoded = PauliFamilyCommutationResult.model_validate(forged)
    assert decoded.source == source and decoded.commutation_matrix == ((1,),)

    error = PhaseFreeQubitPauli(register=register, x_bits=(0,), z_bits=(1,))
    syndrome = StabilizerSyndromeResult.model_validate(
        {
            "check_space": space.model_dump(mode="json"),
            "error": error.model_dump(mode="json"),
            "syndrome": [1],
            "zero_syndrome": True,
        }
    )
    assert syndrome.syndrome == (1,) and syndrome.zero_syndrome

    equivalence = StabilizerErrorEquivalenceResult.model_validate(
        {
            "check_space": space.model_dump(mode="json"),
            "left": error.model_dump(mode="json"),
            "right": error.model_dump(mode="json"),
            "difference": error.model_dump(mode="json"),
            "equivalent_mod_stabilizers": True,
        }
    )
    assert equivalence.left == equivalence.difference
