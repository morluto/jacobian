"""Replay bounded clausal refutations by reverse unit propagation."""

from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

from jacobian._execution import OperationWorkLedger


def read_rup_additions(
    path: Path, *, file_limit: int, addition_limit: int
) -> str | None:
    """Read bounded DRAT additions for independent source-bound replay."""
    with path.open("rb") as stream:
        raw = stream.read(file_limit)
    if len(raw) >= file_limit:
        return None
    # The parent supplies the source clauses and retains proved consequences.
    additions = b"\n".join(
        line for line in raw.splitlines() if not line.startswith((b"i ", b"d "))
    )
    if len(additions) > addition_limit:
        return None
    return additions.decode("ascii")


class _Propagation:
    def __init__(
        self, clauses: tuple[tuple[int, ...], ...], ledger: OperationWorkLedger
    ) -> None:
        self._clauses: list[frozenset[int]] = []
        self._occurrences: dict[int, list[int]] = defaultdict(list)
        self._implications: dict[int, list[int]] = defaultdict(list)
        self._units: set[int] = set()
        self._empty = False
        self._ledger = ledger
        for clause in clauses:
            self.add(frozenset(clause))

    def add(self, clause: frozenset[int]) -> None:
        size = len(clause)
        self._ledger.charge(1 + size)
        if size == 0:
            self._empty = True
        elif size == 1:
            self._units.update(clause)
        elif size == 2:
            # Each falsified literal directly implies the other one.
            left, right = clause
            self._implications[-left].append(right)
            self._implications[-right].append(left)
        else:
            index = len(self._clauses)
            self._clauses.append(clause)
            for literal in clause:
                self._occurrences[literal].append(index)

    def proves(self, clause: frozenset[int], checkpoint: Callable[[], None]) -> bool:
        if self._empty:
            return True
        self._ledger.charge(2 * (1 + len(clause) + len(self._units)))
        assigned = self._units | {-literal for literal in clause}
        if any(-literal in assigned for literal in assigned):
            return True
        pending = deque(assigned)
        falsified: dict[int, int] = defaultdict(int)
        while pending:
            checkpoint()
            literal = pending.popleft()
            implied = self._implications.get(literal, ())
            visits = self._occurrences.get(-literal, ())
            self._ledger.charge(1 + len(implied) + len(visits))
            for forced in implied:
                if -forced in assigned:
                    return True
                if forced not in assigned:
                    assigned.add(forced)
                    pending.append(forced)
            for index in visits:
                constraint = self._clauses[index]
                falsified[index] += 1
                if falsified[index] < len(constraint) - 1:
                    continue
                self._ledger.charge(2 * len(constraint))
                if constraint & assigned:
                    continue
                unassigned = [value for value in constraint if -value not in assigned]
                if not unassigned:
                    return True
                if len(unassigned) == 1:
                    forced = unassigned[0]
                    assigned.add(forced)
                    pending.append(forced)
        return False


def _parse_addition(line: str, variable_count: int) -> frozenset[int]:
    tokens = line.split()
    if not tokens or tokens[-1] != "0":
        raise ValueError("a proof clause must end in zero")
    literals = set()
    for token in tokens[:-1]:
        digits = token.removeprefix("-")
        if len(digits) > len(str(variable_count)) or not digits.isdecimal():
            raise ValueError("invalid proof literal")
        literal = int(token)
        if not 1 <= abs(literal) <= variable_count:
            raise ValueError("proof literal is outside the source variable axis")
        literals.add(literal)
    return frozenset(literals)


def require_rup_refutation(
    clauses: tuple[tuple[int, ...], ...],
    variable_count: int,
    additions: str,
    *,
    work_limit: int,
    checkpoint: Callable[[], None],
) -> None:
    """Accept only a chain of source consequences ending in the empty clause."""
    if not additions.isascii():
        raise ValueError("the private proof must be ASCII")
    ledger = OperationWorkLedger(work_limit)
    ledger.charge(len(additions))
    propagation = _Propagation(clauses, ledger)
    lines = additions.splitlines()
    for index, line in enumerate(lines):
        checkpoint()
        clause = _parse_addition(line, variable_count)
        if not propagation.proves(clause, checkpoint):
            raise ValueError("proof clause does not follow by unit propagation")
        if not clause:
            if index != len(lines) - 1:
                raise ValueError("proof data follows the empty clause")
            return
        propagation.add(clause)
    raise ValueError("the proof does not derive the empty clause")
