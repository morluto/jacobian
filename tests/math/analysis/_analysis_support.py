"""Validation and concurrent precision checks for analysis contracts."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import ModuleType
from typing import Any

import pytest
from pydantic import ValidationError


@contextmanager
def analysis_validation_error() -> Iterator[None]:
    with pytest.raises(ValidationError) as caught:
        yield
    assert caught.value.errors()[0]["type"] not in {"value_error", "assertion_error"}


def assert_precision_isolated[T](
    monkeypatch: pytest.MonkeyPatch,
    owner: ModuleType,
    low: Callable[[], T],
    high: Callable[[], T],
) -> tuple[T, T]:
    """Force real contention while the 32-bit operation is inside Arb."""
    from flint import ctx

    from jacobian import _flint

    ambient = ctx.prec
    expected = low(), high()
    entered, blocked = Event(), Event()
    lock = _flint._CONTEXT_LOCK
    evaluate = owner._evaluate_box_expression
    observed: list[int] = []

    class ObservedLock:
        def acquire(self, *, timeout: float) -> bool:
            if lock.acquire(blocking=False):
                return True
            blocked.set()
            return lock.acquire(timeout=timeout)

        def release(self) -> None:
            lock.release()

    def observe(*args: Any, **kwargs: Any) -> Any:
        observed.append(ctx.prec)
        if not entered.is_set():
            entered.set()
            assert blocked.wait(5), (
                "the other operation never encountered the busy lock"
            )
            assert ctx.prec == 32
        return evaluate(*args, **kwargs)

    def contender() -> T:
        assert entered.wait(5)
        return high()

    monkeypatch.setattr(_flint, "_CONTEXT_LOCK", ObservedLock())
    monkeypatch.setattr(owner, "_evaluate_box_expression", observe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(contender)
        results = low(), pending.result(timeout=5)
    assert observed == [32, 512]
    assert ctx.prec == ambient
    assert results == expected
    return results
