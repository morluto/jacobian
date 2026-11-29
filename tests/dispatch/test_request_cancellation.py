from __future__ import annotations

import threading
import time

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionStage,
    request_cancellation,
    request_cancelled,
    request_checkpoint,
    request_execution,
    request_stage,
)


class _FalseyEvent(threading.Event):
    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize("signal_type", [threading.Event, _FalseyEvent])
def test_unset_legacy_signal_overrides_cancelled_envelope(
    signal_type: type[threading.Event],
) -> None:
    legacy = signal_type()
    envelope = threading.Event()
    envelope.set()

    with request_execution(time.monotonic(), cancellation_signal=envelope):
        with request_cancellation(legacy):
            assert not request_cancelled()
            request_checkpoint("with unset legacy signal")
        assert request_cancelled()
        with pytest.raises(OperationExecutionCancelledError):
            request_checkpoint("with envelope signal")

    assert not request_cancelled()
    request_checkpoint("without cancellation signal")


@pytest.mark.property
@given(
    history=st.lists(
        st.tuples(
            st.sampled_from(("envelope", "legacy", "empty")),
            st.booleans(),
            st.booleans(),
        ),
        min_size=1,
        max_size=10,
    ),
    stage=st.sampled_from(list(OperationExecutionStage)),
)
@example(
    history=[("legacy", True, False)], stage=OperationExecutionStage.REQUEST_PARSING
)
@example(
    history=[
        ("envelope", True, True),
        ("legacy", False, False),
        ("envelope", True, True),
    ],
    stage=OperationExecutionStage.RESULT_PROJECTION,
)
def test_nested_cancellation_restores_the_innermost_signal(
    history: list[tuple[str, bool, bool]],
    stage: OperationExecutionStage,
) -> None:
    def check(active: list[tuple[str, bool, bool]]) -> None:
        legacy = [is_set for kind, is_set, _ in active if kind == "legacy"]
        envelopes = [
            kind != "empty" and is_set for kind, is_set, _ in active if kind != "legacy"
        ]
        expected = (legacy or envelopes or [False])[-1]
        assert request_cancelled() is expected
        if expected:
            with pytest.raises(OperationExecutionCancelledError) as caught:
                request_checkpoint("during nested work")
            assert caught.value.stage is stage
        else:
            request_checkpoint("during nested work")

    def visit(depth: int) -> None:
        check(history[:depth])
        if depth == len(history):
            return
        kind, is_set, truthy = history[depth]
        event = threading.Event() if truthy else _FalseyEvent()
        if is_set:
            event.set()
        scope = (
            request_cancellation(event)
            if kind == "legacy"
            else request_execution(
                0, cancellation_signal=None if kind == "empty" else event
            )
        )
        with scope:
            visit(depth + 1)
        check(history[:depth])

    with request_stage(stage):
        visit(0)
