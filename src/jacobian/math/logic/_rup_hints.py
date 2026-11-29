"""Source-bound reverse unit propagation with explicit clause hints."""

from collections.abc import Callable, Iterable
from pathlib import Path
from stat import S_ISREG

from jacobian._execution import (
    ExecutionResource,
    OperationResourceExhaustedError,
    OperationWorkLedger,
)

PROOF_FILE = "refutation.txt"
PROOF_BYTE_LIMIT = 96 * 1024 * 1024
PROOF_ADDITION_LIMIT = 384_000
_PROOF_WORK_LIMIT = 200_000_000


def literal_bit(literal: int) -> int:
    return 1 << (2 * (abs(literal) - 1) + (literal < 0))


def clause_mask(literals: Iterable[int]) -> int:
    mask = 0
    for literal in literals:
        mask |= literal_bit(literal)
    return mask


def opposite_unit(unit: int) -> int:
    """Flip a literal represented by one bit in the signed variable axis."""
    return 1 << ((unit.bit_length() - 1) ^ 1)


def _decimal(token: bytes, limit: int, digits: int) -> int:
    if len(token) > digits or not token.isdigit():
        raise ValueError("invalid proof index")
    number = int(token)
    if not 1 <= number <= limit:
        raise ValueError("proof index outside the available axis")
    return number


def _proof_clause(tokens: list[bytes], order: int, digits: int) -> tuple[int, ...]:
    literals = []
    for token in tokens:
        if token.startswith(b"-"):
            literals.append(-_decimal(token[1:], order, digits))
        else:
            literals.append(_decimal(token, order, digits))
    if len({abs(literal) for literal in literals}) != len(literals):
        raise ValueError("a proof clause repeats a variable")
    return tuple(literals)


def _conflicts(
    available: list[int],
    hints: list[bytes],
    target: tuple[int, ...],
    hint_digits: int,
) -> bool:
    forced = clause_mask(-literal for literal in target)
    falsified = clause_mask(target)
    for position, token in enumerate(hints):
        clause = available[_decimal(token, len(available) - 1, hint_digits)]
        if clause & forced:
            return False
        remaining = clause & ~falsified
        if not remaining:
            return position + 1 == len(hints)
        if remaining & (remaining - 1):
            return False
        forced |= remaining
        falsified |= opposite_unit(remaining)
    return False


def require_hinted_refutation(
    clauses: tuple[tuple[int, ...], ...],
    order: int,
    path: Path,
    *,
    checkpoint: Callable[[], None],
) -> None:
    """Check each claimed consequence, including the final empty clause."""
    # The source owns the first clause indices. The ith addition introduces the
    # next index. A hint may cite only a source clause or an earlier addition.
    available = [0, *(clause_mask(clause) for clause in clauses)]
    ledger = OperationWorkLedger(_PROOF_WORK_LIMIT)
    digits = len(str(order))
    hint_digits = len(str(len(clauses) + PROOF_ADDITION_LIMIT))
    # A valid replay assigns each variable at most once, then has one conflict.
    line_limit = order * (digits + 2) + (order + 1) * (hint_digits + 1) + 4
    metadata = path.lstat()
    if not S_ISREG(metadata.st_mode):
        raise ValueError("the worker proof must be a regular file")
    if metadata.st_size > PROOF_BYTE_LIMIT:
        raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
    consumed = 0
    with path.open("rb") as stream:
        for _ in range(PROOF_ADDITION_LIMIT):
            checkpoint()
            line = stream.readline(line_limit + 1)
            if not line:
                raise ValueError("proof never derives an empty clause")
            consumed += len(line)
            if consumed > PROOF_BYTE_LIMIT:
                raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
            if len(line) > line_limit:
                raise ValueError("proof record exceeds the source-axis bound")
            ledger.charge(len(line))
            tokens = line.split()
            if len(tokens) < 3 or tokens[-1] != b"0":
                raise ValueError("proof record lacks its terminator")
            separator = tokens.index(b"0")
            hints = tokens[separator + 1 : -1]
            if separator > order or len(hints) > order + 1:
                raise ValueError("proof record exceeds the source-axis bound")
            target = _proof_clause(tokens[:separator], order, digits)
            ledger.charge(1 + len(target) + len(hints))
            if not _conflicts(available, hints, target, hint_digits):
                raise ValueError("proof hints did not derive a contradiction")
            if not target:
                if stream.read(1):
                    raise ValueError("proof data follows the empty clause")
                return
            available.append(clause_mask(target))
    raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
