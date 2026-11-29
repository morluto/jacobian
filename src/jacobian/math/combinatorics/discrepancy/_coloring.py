"""Exact discrepancies of signed colorings on admitted set systems."""

from collections.abc import Iterable, Iterator
from itertools import product

from jacobian._execution import request_checkpoint


def signed_set_sums(
    sets: tuple[tuple[int, ...], ...], coloring: tuple[int, ...]
) -> Iterator[int]:
    return (sum(coloring[element] for element in subset) for subset in sets)


def maximum_imbalance(signed_sums: Iterable[int]) -> int:
    return max((abs(total) for total in signed_sums), default=0)


def _exact_scan_work(ground_size: int, sets: tuple[tuple[int, ...], ...]) -> int:
    output_work = 1 + ground_size + len(sets) + sum(map(len, sets))
    # Global sign reversal preserves every absolute imbalance.
    return ((1 << max(0, ground_size - 1)) + 1) * output_work


def _coloring_scores(
    ground_size: int, sets: tuple[tuple[int, ...], ...]
) -> Iterator[tuple[tuple[int, ...], int]]:
    if not ground_size:
        yield (), 0
        return
    for index, tail in enumerate(product((-1, 1), repeat=ground_size - 1)):
        if index % 256 == 0:
            request_checkpoint("during exact discrepancy enumeration")
        coloring = (-1, *tail)
        yield coloring, maximum_imbalance(signed_set_sums(sets, coloring))
