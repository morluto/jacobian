"""Exact primes through a caller-admitted finite cutoff."""

from math import isqrt


def primes_through(bound: int) -> tuple[int, ...]:
    """Return every prime ``p <= bound`` by exact sieve."""

    if bound < 2:
        return ()
    sieve = bytearray(b"\x01") * (bound + 1)
    sieve[0:2] = b"\x00\x00"
    for factor in range(2, isqrt(bound) + 1):
        if sieve[factor]:
            sieve[factor * factor : bound + 1 : factor] = b"\x00" * (
                (bound - factor * factor) // factor + 1
            )
    return tuple(index for index, flagged in enumerate(sieve) if flagged)
