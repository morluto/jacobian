"""Balanced clausal encoding of an integer cardinality floor."""


def totalizer_floor(
    atoms: tuple[int, ...], threshold: int, first_auxiliary: int
) -> tuple[list[tuple[int, ...]], int, int]:
    """Return clauses, floor atom, and first unused variable for an admitted floor.

    Atoms are distinct positive IDs below the first auxiliary variable. The
    caller admits 1 <= threshold <= len(atoms) before constructing this tree.
    Asserting the floor atom allows exactly those source assignments with at
    least threshold true atoms. Child order does not change that projection.
    """
    clauses: list[tuple[int, ...]] = []
    next_variable = first_auxiliary

    def merge(start: int, stop: int) -> tuple[int, ...]:
        nonlocal next_variable
        if stop - start == 1:
            return (atoms[start],)
        middle = (start + stop) // 2
        left = merge(start, middle)
        right = merge(middle, stop)
        width = min(threshold, len(left) + len(right))
        total = tuple(range(next_variable, next_variable + width))
        next_variable += width
        # A sum reaching i+j+1 means one child exceeds its proposed
        # contribution. Missing entries of either child are false.
        for i in range(len(left) + 1):
            for j in range(min(len(right) + 1, width - i)):
                clause = [-total[i + j]]
                if i < len(left):
                    clause.append(left[i])
                if j < len(right):
                    clause.append(right[j])
                clauses.append(tuple(clause))
        return total

    floor = merge(0, len(atoms))[-1]
    return clauses, floor, next_variable


def proof_clause_axis(
    clauses: list[tuple[int, ...]],
) -> tuple[dict[int, int], tuple[tuple[int, ...], ...]]:
    """Translate source atoms to first-occurrence proof indices."""
    axis: dict[int, int] = {}
    for clause in clauses:
        for literal in clause:
            axis.setdefault(abs(literal), len(axis) + 1)
    normalized = tuple(
        tuple(axis[value] if value > 0 else -axis[-value] for value in clause)
        for clause in clauses
    )
    return axis, normalized
