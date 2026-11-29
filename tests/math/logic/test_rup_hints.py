from pathlib import Path

import pytest

from jacobian._execution import (
    ExecutionResource,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
)
from jacobian.math.logic._rup_hints import PROOF_BYTE_LIMIT, require_hinted_refutation

_SOURCE = ((1, 2), (1, -2), (-1, 2), (-1, -2))
# Falsifying x makes the first pair conflict. With x established, the second
# pair conflicts as well. Indices 1 to 4 belong to the source, and 5 is the unit x.
_PROOF = b"1 0 1 2 0\n0 5 3 4 0\n"


def test_hints_refute_the_source(tmp_path: Path) -> None:
    trace = tmp_path / "proof"
    trace.write_bytes(_PROOF)
    require_hinted_refutation(_SOURCE, 2, trace, checkpoint=lambda: None)


@pytest.mark.parametrize(
    ("trace_bytes", "reason"),
    [
        (b"1 0 1 0\n0 5 3 4 0\n", "did not derive a contradiction"),
        (b"1 0 5 2 0\n0 5 3 4 0\n", "outside the available axis"),
        (b"1 0 1 2 0\n", "never derives an empty clause"),
        (_PROOF + b"0 1 0\n", "data follows the empty clause"),
    ],
    ids=("broken-chain", "forward-reference", "truncated", "trailing"),
)
def test_invalid_hint_trace_cannot_prove_unsatisfiability(
    tmp_path: Path, trace_bytes: bytes, reason: str
) -> None:
    trace = tmp_path / "proof"
    trace.write_bytes(trace_bytes)
    with pytest.raises(ValueError, match=reason):
        require_hinted_refutation(_SOURCE, 2, trace, checkpoint=lambda: None)


def test_replay_honors_expiry_between_proof_steps(tmp_path: Path) -> None:
    trace = tmp_path / "proof"
    trace.write_bytes(_PROOF)
    phases = iter(("first step", "before final contradiction"))

    def checkpoint() -> None:
        if next(phases) == "before final contradiction":
            raise OperationExecutionTimeoutError("request elapsed during proof replay")

    with pytest.raises(OperationExecutionTimeoutError):
        require_hinted_refutation(_SOURCE, 2, trace, checkpoint=checkpoint)


def test_refutation_file_cap_precedes_parsing(tmp_path: Path) -> None:
    trace = tmp_path / "proof"
    with trace.open("wb") as stream:
        stream.truncate(PROOF_BYTE_LIMIT + 1)
    with pytest.raises(OperationResourceExhaustedError) as error:
        require_hinted_refutation(_SOURCE, 2, trace, checkpoint=lambda: None)
    assert error.value.resource == ExecutionResource.OUTPUT
