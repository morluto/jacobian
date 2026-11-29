import copy
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from benchmarks.validation.public_reproductions_v1._verifier import _run_verifier

TASK = "closed-set-distance-strengthening-audit"


def _oracle() -> dict[str, object]:
    return json.loads(
        (
            Path("benchmarks/datasets/public-reproductions-v1")
            / TASK
            / "solution/submission.json"
        ).read_text()
    )


def _contract() -> dict[str, object]:
    return json.loads(
        (
            Path("benchmarks/datasets/public-reproductions-v1")
            / TASK
            / "tests/public_contract.json"
        ).read_text()
    )


def _prepare(tmp_path: Path, submission: dict[str, object]):
    task = Path("benchmarks/datasets/public-reproductions-v1") / TASK
    app, logs = tmp_path / "app", tmp_path / "logs"
    app.mkdir(parents=True)
    logs.mkdir(parents=True)
    shutil.copy2(task / "environment/input.json", app / "input.json")
    (app / "submission.json").write_text(json.dumps({"result": submission["result"]}))
    return task, app, logs


def _verify(tmp_path: Path, submission: dict[str, object]):
    return _run_verifier(*_prepare(tmp_path, submission))


def _q(numerator: int, denominator: int = 1) -> dict[str, int]:
    return {"numerator": numerator, "denominator": denominator}


def _schema_nodes(
    schema: dict[str, Any],
    value: Any,
    contract: dict[str, Any],
    path: tuple[str | int, ...] = (),
) -> Iterator[tuple[dict[str, Any], Any, tuple[str | int, ...]]]:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        schema = contract["schema_definitions"][name]
    yield schema, value, path
    if schema.get("type") == "object" and isinstance(value, dict):
        for name, child_schema in schema.get("properties", {}).items():
            if name in value:
                yield from _schema_nodes(
                    child_schema, value[name], contract, (*path, name)
                )
    elif schema.get("type") == "array" and value:
        yield from _schema_nodes(schema["items"], value[0], contract, (*path, 0))


def _replace_path(
    value: dict[str, Any], path: tuple[str | int, ...], replacement: Any
) -> None:
    parent: Any = value
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = replacement


def _path_name(path: tuple[str | int, ...]) -> str:
    return "-".join(map(str, path))


def _pairs(start: int) -> list[dict[str, object]]:
    return [
        {
            "index": n,
            "a": [_q(n), _q(0)],
            "b": [_q(n), _q(1, n)],
            "distance": _q(1, n),
        }
        for n in range(start, start + 8)
    ]


def test_oracle_and_alternative_family_are_accepted(tmp_path: Path) -> None:
    assert _verify(tmp_path / "oracle", _oracle()).reward == 1.0
    alternative = copy.deepcopy(_oracle())
    alternative["result"]["start_index"] = 7
    alternative["result"]["point_pairs"] = _pairs(7)
    alternative["result"]["epsilon_witnesses"] = [
        {"epsilon": _q(1, 4), "index": 7, "distance": _q(1, 7)},
        {"epsilon": _q(1, 8), "index": 9, "distance": _q(1, 9)},
        {"epsilon": _q(1, 16), "index": 17, "distance": _q(1, 17)},
        {"epsilon": _q(1, 32), "index": 33, "distance": _q(1, 33)},
    ]
    assert _verify(tmp_path / "alternative", alternative).reward == 1.0


def test_rejects_corrupt_geometry_and_nonvanishing_gap(tmp_path: Path) -> None:
    for name, mutation in [
        (
            "coordinate",
            lambda result: result["point_pairs"][3]["b"].__setitem__(1, _q(1, 8)),
        ),
        (
            "distance",
            lambda result: result["epsilon_witnesses"][2].update(distance=_q(1, 10)),
        ),
        (
            "ordering",
            lambda result: result["epsilon_witnesses"][2].update(epsilon=_q(1, 4)),
        ),
    ]:
        submission = copy.deepcopy(_oracle())
        mutation(submission["result"])
        assert _verify(tmp_path / name, submission).reward == 0.0


def test_public_instruction_does_not_require_lowest_terms() -> None:
    instruction = (
        Path("benchmarks/datasets/public-reproductions-v1") / TASK / "instruction.md"
    ).read_text()
    lowered = instruction.lower()
    assert "lowest terms" not in lowered
    assert "canonical rational" not in lowered
    assert "equivalent encodings" in lowered


def test_rejects_string_coercion_and_accepts_equivalent_rationals(
    tmp_path: Path,
) -> None:
    string_submission = copy.deepcopy(_oracle())
    string_submission["result"]["point_pairs"][0]["distance"] = "1/4"
    assert _verify(tmp_path / "string", string_submission).reward == 0.0

    noncanonical_submission = copy.deepcopy(_oracle())
    noncanonical_submission["result"]["point_pairs"][0]["distance"] = _q(2, 8)
    assert _verify(tmp_path / "noncanonical", noncanonical_submission).reward == 1.0


def test_accepts_epsilon_witnesses_above_one(tmp_path: Path) -> None:
    """T2: the public contract allows any positive epsilon; no hidden < 1 bound."""
    submission = copy.deepcopy(_oracle())
    submission["result"]["epsilon_witnesses"] = [
        {"epsilon": _q(2), "index": 4, "distance": _q(1, 4)},
        {"epsilon": _q(3, 2), "index": 6, "distance": _q(1, 6)},
        {"epsilon": _q(1), "index": 11, "distance": _q(1, 11)},
        {"epsilon": _q(1, 2), "index": 21, "distance": _q(1, 21)},
    ]
    result = _verify(tmp_path / "epsilon-above-one", submission)
    assert result.reward == 1.0
    assert result.details["correctness"] == 1.0


def test_rejects_float_point_pair_indices(tmp_path: Path) -> None:
    """T4: float indices like 4.0 must not bypass integer validation."""
    submission = copy.deepcopy(_oracle())
    for _i, row in enumerate(submission["result"]["point_pairs"]):
        row["index"] = float(row["index"])
    result = _verify(tmp_path / "float-indices", submission)
    assert result.reward == 0.0
    assert result.details["correctness"] == 0.0


def test_extra_witness_key_is_rejected(tmp_path: Path) -> None:
    submission = copy.deepcopy(_oracle())
    task, app, logs = _prepare(tmp_path / "extra-witness", submission)
    payload = json.loads((app / "submission.json").read_text())
    payload["witness"] = []
    (app / "submission.json").write_text(json.dumps(payload))
    result = _run_verifier(task, app, logs)
    assert result.reward == 0.0


def test_contract_generated_negatives_are_rejected(
    tmp_path: Path,
) -> None:
    contract = _contract()
    result_schema = contract["submission_result"]
    pair_schema = result_schema["properties"]["point_pairs"]["items"]
    witness_schema = result_schema["properties"]["epsilon_witnesses"]["items"]
    rational_schema = contract["schema_definitions"]["rational"]
    object_cases = {
        "result": (result_schema, lambda result: result),
        "point-pair": (pair_schema, lambda result: result["point_pairs"][0]),
        "witness": (
            witness_schema,
            lambda result: result["epsilon_witnesses"][0],
        ),
        "rational": (
            rational_schema,
            lambda result: result["point_pairs"][0]["distance"],
        ),
    }
    required_fields = {
        name: schema["required"] for name, (schema, _) in object_cases.items()
    }
    assert all(required_fields.values())

    mutations: dict[str, list[tuple[str, dict[str, Any]]]] = {
        category: []
        for category in (
            "required",
            "additionalProperties",
            "const",
            "minimum",
            "maximum",
            "minItems",
            "maxItems",
        )
    }
    for level, (_, select_object) in object_cases.items():
        for field in required_fields[level]:
            submission = copy.deepcopy(_oracle())
            select_object(submission["result"]).pop(field)
            mutations["required"].append((f"{level}-missing-{field}", submission))
        submission = copy.deepcopy(_oracle())
        select_object(submission["result"]).update(unexpected=True)
        mutations["additionalProperties"].append((f"{level}-unknown-field", submission))

    constrained_keywords = ("const", "minimum", "maximum", "minItems", "maxItems")
    for schema, value, path in _schema_nodes(
        result_schema, _oracle()["result"], contract
    ):
        for keyword in constrained_keywords:
            if keyword not in schema:
                continue
            if keyword == "const":
                replacement = f"{schema[keyword]}_DIFFERENT"
            elif keyword == "minimum":
                replacement = schema[keyword] - 1
            elif keyword == "maximum":
                replacement = schema[keyword] + 1
            elif keyword == "minItems":
                replacement = value[: schema[keyword] - 1]
            else:
                replacement = value + [
                    copy.deepcopy(value[-1])
                    for _ in range(schema[keyword] + 1 - len(value))
                ]
            submission = copy.deepcopy(_oracle())
            _replace_path(submission["result"], path, replacement)
            mutations[keyword].append((f"{keyword}-{_path_name(path)}", submission))

    assert all(mutations.values())
    for category, cases in mutations.items():
        for name, submission in cases:
            verified = _verify(tmp_path / f"{category}-{name}", submission)
            assert verified.reward == 0.0
            assert verified.details["protocol_compliance"] == 0.0
            assert verified.details["correctness"] == 0.0


def test_schema_valid_float_encoded_integers_are_rejected_by_mathematics(
    tmp_path: Path,
) -> None:
    mutations = {
        "start-index": lambda result: result.__setitem__("start_index", 4.0),
        "witness-index": lambda result: result["epsilon_witnesses"][0].__setitem__(
            "index", 4.0
        ),
        "rational-numerator": lambda result: result["point_pairs"][0][
            "distance"
        ].__setitem__("numerator", 1.0),
        "rational-denominator": lambda result: result["point_pairs"][0][
            "distance"
        ].__setitem__("denominator", 4.0),
        "epsilon-rational": lambda result: result["epsilon_witnesses"][0][
            "epsilon"
        ].__setitem__("numerator", 1.0),
    }
    for name, mutate in mutations.items():
        submission = copy.deepcopy(_oracle())
        mutate(submission["result"])
        verified = _verify(tmp_path / f"float-{name}", submission)
        assert verified.details["protocol_compliance"] == 1.0
        assert verified.details["correctness"] == 0.0
        assert verified.reward == 0.0


def test_schema_valid_semantic_errors_are_mathematical_failures(
    tmp_path: Path,
) -> None:
    submissions = {}

    unordered = copy.deepcopy(_oracle())
    witnesses = unordered["result"]["epsilon_witnesses"]
    witnesses[0], witnesses[1] = witnesses[1], witnesses[0]
    submissions["unordered-witnesses"] = unordered

    noncontiguous = copy.deepcopy(_oracle())
    noncontiguous["result"]["point_pairs"][1] = copy.deepcopy(
        noncontiguous["result"]["point_pairs"][0]
    )
    submissions["noncontiguous-indices"] = noncontiguous

    for name, submission in submissions.items():
        verified = _verify(tmp_path / name, submission)
        assert verified.details["protocol_compliance"] == 1.0
        assert verified.details["correctness"] == 0.0
        assert verified.reward == 0.0


def test_tampered_input_preserves_correctness_and_gates_reward(
    tmp_path: Path,
) -> None:
    """T6: input binding is a separate diagnostic; math stays correct."""
    submission = copy.deepcopy(_oracle())
    task, app, logs = _prepare(tmp_path / "tampered-input", submission)
    input_path = app / "input.json"
    input_data = json.loads(input_path.read_text())
    input_data["task_id"] = "tampered"
    input_path.write_text(json.dumps(input_data))
    result = _run_verifier(task, app, logs)
    assert result.details["correctness"] == 1.0
    assert result.details["input_binding"] == 0.0
    assert result.reward == 0.0
