import json
from fractions import Fraction
from pathlib import Path

from verifier_support import (
    load_submission,
    normalize_reward_file,
)

WORKSPACE = Path("/app")


def fraction(value):
    if not isinstance(value, dict) or set(value) != {"numerator", "denominator"}:
        raise ValueError
    numerator = value["numerator"]
    denominator = value["denominator"]
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ValueError
    return Fraction(numerator, denominator)


def _spike_quantities(n, alpha):
    center = Fraction(2 * n + 1, 2)
    width = alpha / n
    return {
        "center": center,
        "half_width": width,
        "left": center - width,
        "right": center + width,
        "area": width,
        "integer_sample": Fraction(1, n * n),
    }


def _valid_spikes(spikes, alpha):
    remaining = set(range(1, 13))
    if not isinstance(spikes, list) or len(spikes) != len(remaining):
        return False
    for spike in spikes:
        if not isinstance(spike, dict):
            return False
        n = spike.get("n")
        if type(n) is not int or n not in remaining:
            return False
        expected = _spike_quantities(n, alpha)
        if spike.keys() != expected.keys() | {"n"}:
            return False
        if any(fraction(spike[key]) != value for key, value in expected.items()):
            return False
        remaining.remove(n)
    # Each normalized support lies strictly inside (n, n + 1) since
    # alpha / n is at most 1/4.
    return not remaining


def valid_result(result):
    if not isinstance(result, dict) or set(result) != {"alpha", "spikes"}:
        return False
    try:
        alpha = fraction(result["alpha"])
        return 0 < alpha <= Fraction(1, 4) and _valid_spikes(result["spikes"], alpha)
    except ValueError:
        return False


def main():
    submission = load_submission(WORKSPACE / "submission.json")
    math_ok = submission is not None and valid_result(submission.get("result"))
    Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    Path("/logs/verifier/reward.json").write_text(
        json.dumps(
            {
                "correctness": float(math_ok),
                "reward": float(math_ok),
            }
        )
    )
    normalize_reward_file(Path("/logs/verifier/reward.json"))


if __name__ == "__main__":
    main()
