import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from verifier_support import (
    aggregate_reward,
    load_submission,
    normalize_reward_file,
    workspace_input_is_bound,
)

WORKSPACE, TESTS = Path("/app"), Path("/tests")


def _frozen() -> dict[str, Any]:
    """Load the frozen verifier input from the hidden tests copy.

    Mathematical validation always uses the frozen verifier input, independent
    of whether the agent-visible input is bound.  Input binding is reported as
    a separate diagnostic via ``workspace_input_is_bound``.
    """
    try:
        hidden = TESTS / "input.json"
        if hidden.is_symlink():
            return {}
        value = json.loads(hidden.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _integer(value: object) -> int | None:
    return value if type(value) is int else None


def _rational(value: dict[str, Any]) -> Fraction | None:
    numerator = value["numerator"]
    denominator = value["denominator"]
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        return None
    try:
        return Fraction(numerator, denominator)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _point(value: list[Any]) -> tuple[Fraction, Fraction] | None:
    coordinates = tuple(_rational(item) for item in value)
    return None if any(item is None for item in coordinates) else coordinates


def _pair_row(row: dict[str, Any], index: int) -> bool:
    if _integer(row["index"]) is None or row["index"] != index:
        return False
    a, b, distance = _point(row["a"]), _point(row["b"]), _rational(row["distance"])
    return (
        a == (Fraction(index), Fraction(0))
        and b == (Fraction(index), Fraction(1, index))
        and distance == Fraction(1, index)
    )


def _witness_fields(
    witness: dict[str, Any],
) -> tuple[Fraction, int, Fraction] | None:
    epsilon = _rational(witness["epsilon"])
    index = _integer(witness["index"])
    distance = _rational(witness["distance"])
    if epsilon is None or index is None or distance is None or not (epsilon > 0):
        return None
    return epsilon, index, distance


def _result(value: dict[str, Any], frozen: dict[str, Any]) -> bool:
    if frozen.get("prediction_label") is not False:
        return False
    start = _integer(value["start_index"])
    pairs = value["point_pairs"]
    sample_count = _integer(frozen.get("sample_count"))
    if (
        start is None
        or sample_count is None
        or len(pairs) != sample_count
        or {row["index"] for row in pairs} != set(range(start, start + sample_count))
    ):
        return False
    for row in pairs:
        if not _pair_row(row, row["index"]):
            return False
    prior_epsilon: Fraction | None = None
    prior_index = -1
    for witness in value["epsilon_witnesses"]:
        parsed = _witness_fields(witness)
        if parsed is None:
            return False
        epsilon, index, distance = parsed
        if (
            index < start
            or index > 100000
            or distance != Fraction(1, index)
            or not distance < epsilon
            or (
                prior_epsilon is not None
                and (epsilon >= prior_epsilon or index <= prior_index)
            )
        ):
            return False
        prior_epsilon, prior_index = epsilon, index
    return True


def main() -> None:
    submission = load_submission(require_input_binding=False)
    protocol_ok = submission is not None
    input_bound = workspace_input_is_bound()
    math_correct = bool(protocol_ok and _result(submission["result"], _frozen()))
    correct = bool(protocol_ok and input_bound and math_correct)
    reward = aggregate_reward(
        correctness=correct,
    )
    out = Path("/logs/verifier")
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.json").write_text(
        json.dumps(
            {
                "correctness": float(math_correct),
                "input_binding": float(input_bound),
                "protocol_compliance": float(protocol_ok),
                "reward": reward,
            }
        )
    )
    normalize_reward_file(out / "reward.json")


if __name__ == "__main__":
    main()
