"""Exact discrepancies of signed colorings on admitted set systems."""

from collections.abc import Iterable, Iterator


def signed_set_sums(
    sets: tuple[tuple[int, ...], ...], coloring: tuple[int, ...]
) -> Iterator[int]:
    return (sum(coloring[element] for element in subset) for subset in sets)


def maximum_imbalance(signed_sums: Iterable[int]) -> int:
    return max((abs(total) for total in signed_sums), default=0)
