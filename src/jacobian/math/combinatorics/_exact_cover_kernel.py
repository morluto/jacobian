"""Deterministic bounded Algorithm X kernel for generalized exact cover."""

from __future__ import annotations

from dataclasses import dataclass

from jacobian._execution import report_request_progress, request_checkpoint
from jacobian.math.combinatorics.exact_cover import GeneralizedExactCoverInstance


@dataclass(frozen=True, slots=True)
class _SearchState:
    uncovered_primary: int
    available_rows: int
    selected_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FoundCover:
    selected_rows: tuple[int, ...]
    visited_nodes: int


@dataclass(frozen=True, slots=True)
class ExhaustedSearch:
    visited_nodes: int


@dataclass(frozen=True, slots=True)
class UnresolvedFrontier:
    frontier_prefixes: tuple[tuple[int, ...], ...]
    visited_nodes: int


type ExactCoverKernelResult = FoundCover | ExhaustedSearch | UnresolvedFrontier


@dataclass(frozen=True, slots=True)
class _Traversal:
    root: _SearchState
    item_rows: list[int]
    row_primary_masks: list[int]
    row_conflicts: list[int]

    def state_at(self, prefix: tuple[int, ...]) -> _SearchState:
        state = self.root
        for row in prefix:
            for child in self.children(state):
                if child.selected_rows[-1] == row:
                    state = child
                    break
            else:
                raise ValueError("fixed-row prefix is not a semantic traversal prefix")
        return state

    def children(self, state: _SearchState) -> tuple[_SearchState, ...]:
        chosen_rows = 0
        fewest = len(self.row_primary_masks) + 1
        remaining = state.uncovered_primary
        while remaining:
            bit = remaining & -remaining
            item = bit.bit_length() - 1
            candidates = self.item_rows[item] & state.available_rows
            candidate_count = candidates.bit_count()
            if candidate_count == 0:
                return ()
            if candidate_count < fewest:
                fewest = candidate_count
                chosen_rows = candidates
            remaining ^= bit
        children = []
        while chosen_rows:
            bit = chosen_rows & -chosen_rows
            row = bit.bit_length() - 1
            children.append(
                _SearchState(
                    uncovered_primary=state.uncovered_primary
                    & ~self.row_primary_masks[row],
                    available_rows=state.available_rows & ~self.row_conflicts[row],
                    selected_rows=(*state.selected_rows, row),
                )
            )
            chosen_rows ^= bit
        return tuple(children)


def _index_traversal(instance: GeneralizedExactCoverInstance) -> _Traversal:
    items = (*instance.primary_items, *instance.secondary_items)
    item_index = {item: index for index, item in enumerate(items)}
    primary_count = len(instance.primary_items)
    item_rows = [0] * len(items)
    row_item_indices: list[tuple[int, ...]] = []
    row_primary_masks: list[int] = []
    for row_index, row in enumerate(instance.rows):
        indices = tuple(item_index[item] for item in row.items)
        row_item_indices.append(indices)
        primary_mask = 0
        for index in indices:
            item_rows[index] |= 1 << row_index
            if index < primary_count:
                primary_mask |= 1 << index
        row_primary_masks.append(primary_mask)
    row_conflicts = []
    for indices in row_item_indices:
        conflicts = 0
        for index in indices:
            conflicts |= item_rows[index]
        row_conflicts.append(conflicts)
    root = _SearchState(
        uncovered_primary=(1 << primary_count) - 1,
        available_rows=(1 << len(instance.rows)) - 1,
        selected_rows=(),
    )
    return _Traversal(root, item_rows, row_primary_masks, row_conflicts)


def search_generalized_exact_cover(
    instance: GeneralizedExactCoverInstance,
    search_node_limit: int,
    fixed_rows: tuple[int, ...] = (),
) -> ExactCoverKernelResult:
    """Search a deterministic prefix and retain every unresolved subtree."""

    if search_node_limit < 1:
        raise ValueError("search_node_limit must be positive")
    traversal = _index_traversal(instance)
    stack = [traversal.state_at(fixed_rows)]
    visited = 0
    while stack and visited < search_node_limit:
        state = stack.pop()
        visited += 1
        if visited == 1 or visited % 256 == 0:
            request_checkpoint("during exact-cover search")
            report_request_progress(visited, message="exact-cover search nodes visited")
        if state.uncovered_primary == 0:
            return FoundCover(
                selected_rows=state.selected_rows,
                visited_nodes=visited,
            )
        children = traversal.children(state)
        stack.extend(reversed(children))
    if stack:
        return UnresolvedFrontier(
            frontier_prefixes=tuple(state.selected_rows for state in reversed(stack)),
            visited_nodes=visited,
        )
    return ExhaustedSearch(visited_nodes=visited)


def split_exact_cover_prefix(
    instance: GeneralizedExactCoverInstance,
    fixed_rows: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Split one semantic traversal prefix into disjoint complete children."""

    traversal = _index_traversal(instance)
    state = traversal.state_at(fixed_rows)
    if state.uncovered_primary == 0:
        raise ValueError("a completed cover cannot be split as an unresolved shard")
    return tuple(child.selected_rows for child in traversal.children(state))


__all__ = [
    "ExactCoverKernelResult",
    "ExhaustedSearch",
    "FoundCover",
    "UnresolvedFrontier",
    "search_generalized_exact_cover",
    "split_exact_cover_prefix",
]
