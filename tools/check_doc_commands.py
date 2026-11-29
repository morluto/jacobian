"""Check Make and focused-test commands embedded in contributor documentation."""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.makefile_catalog import (  # noqa: E402
    MakefileCatalogError,
    read_makefile,
)

DEFAULT_DOCUMENTS = (
    Path("README.md"),
    Path("README.zh-CN.md"),
    Path("CONTRIBUTING.md"),
    Path("docs/reference/testing-strategy.md"),
    Path(".github/pull_request_template.md"),
    Path("benchmarks/docs/benchmark-contracts.md"),
    Path("benchmarks/docs/author-harbor-benchmark-task.md"),
    Path("benchmarks/docs/run-agent-evaluations.md"),
)
SHELL_FENCE_LANGUAGES = {"bash", "console", "sh", "shell"}
MAKE_TARGET = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class CommandExample:
    line: int
    text: str
    in_fence: bool


_REQUIRED_VAR = re.compile(r'@?test\s+-n\s+"\$\((\w+)\)"')
_CHAINED_REQUIRED = re.compile(r'-a\s+-n\s+"\$\((\w+)\)"')


def _make_requirements(root: Path) -> dict[str, set[str]]:
    """Read literal targets once and propagate their leading recipe guards."""

    dependents: dict[str, set[str]] = defaultdict(set)
    rules: dict[str, list[tuple[bool, list[str]]]] = defaultdict(list)
    targets: tuple[str, ...] = ()
    recipe: list[str] = []
    physical_lines = iter(read_makefile(root).splitlines())
    for line in physical_lines:
        if line.startswith("\t"):
            if targets:
                recipe.append(line)
            continue
        while line.endswith("\\"):
            line = line[:-1] + " " + next(physical_lines, "").lstrip()
        declaration = line.partition("#")[0].strip()
        if not declaration:
            continue
        targets = ()
        names, colon, rest = declaration.partition(":")
        names_in_rule = names.split()
        if (
            not colon
            or not names_in_rule
            or not all(MAKE_TARGET.fullmatch(n) for n in names_in_rule)
        ):
            continue
        independent = rest.startswith(":")
        if independent:
            rest = rest[1:]
        if rest.startswith("="):
            continue
        targets = tuple(names_in_rule)
        recipe = []
        prerequisites, separator, inline_recipe = rest.partition(";")
        if separator:
            recipe.append(inline_recipe)
        for name in targets:
            rules[name].append((independent, recipe))
        for prerequisite in prerequisites.split():
            if MAKE_TARGET.fullmatch(prerequisite):
                dependents[prerequisite].update(targets)

    required = {
        name: _rule_guards(declarations) for name, declarations in rules.items()
    }
    _propagate_guards(required, dependents)
    return required


def _rule_guards(declarations: list[tuple[bool, list[str]]]) -> set[str]:
    """Single-colon recipes replace earlier ones. Double-colon recipes all run."""
    guards: set[str] = set()
    for independent, lines in declarations:
        if lines:
            if not independent:
                guards.clear()
            guards.update(_leading_required_vars(lines))
    return guards


def _propagate_guards(
    required: dict[str, set[str]], dependents: dict[str, set[str]]
) -> None:
    # Each guard travels to every dependent that can reach it, including cycles.
    pending = deque(name for name, guards in required.items() if guards)
    while pending:
        name = pending.popleft()
        for target in dependents.get(name, ()):
            if not required[name] <= required[target]:
                required[target].update(required[name])
                pending.append(target)


def _leading_required_vars(recipe_lines: list[str]) -> set[str]:
    """Collect required variables from leading test guards in a recipe."""

    required: set[str] = set()
    for line in recipe_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("@if ", "if ")):
            break
        match = _REQUIRED_VAR.match(stripped)
        if not match:
            break
        if " -o " in stripped:
            continue
        required.add(match.group(1))
        for chained in _CHAINED_REQUIRED.finditer(stripped):
            required.add(chained.group(1))
    return required


def _logical_shell_lines(lines: list[tuple[int, str]]) -> list[CommandExample]:
    examples: list[CommandExample] = []
    start_line = 0
    current: list[str] = []
    for line_number, line in lines:
        stripped = line.strip()
        if not current:
            start_line = line_number
        if stripped.endswith("\\"):
            current.append(stripped[:-1].rstrip())
            continue
        current.append(stripped)
        if any("make " in part for part in current):
            examples.append(CommandExample(start_line, " ".join(current), True))
        current = []
    if current and any("make " in part for part in current):
        examples.append(CommandExample(start_line, " ".join(current), True))
    return examples


def command_examples(document: Path) -> list[CommandExample]:
    """Extract shell fenced blocks and inline command examples from Markdown."""

    lines = document.read_text(encoding="utf-8").splitlines()
    examples: list[CommandExample] = []
    in_fence = False
    shell_fence = False
    shell_lines: list[tuple[int, str]] = []
    for line_number, line in enumerate(lines, start=1):
        fence = re.match(r"^\s*```\s*([^\s`]*)\s*$", line)
        if fence:
            if in_fence and shell_fence:
                examples.extend(_logical_shell_lines(shell_lines))
                shell_lines = []
            in_fence = not in_fence
            shell_fence = in_fence and fence.group(1).lower() in SHELL_FENCE_LANGUAGES
            continue
        if in_fence:
            if shell_fence:
                shell_lines.append((line_number, line))
            continue
        for match in re.finditer(r"`([^`\n]+)`", line):
            text = match.group(1)
            if "make " in text:
                examples.append(CommandExample(line_number, text, False))
    return examples


def _is_placeholder(value: str) -> bool:
    return "<" in value or ">" in value or "..." in value or "*" in value


def _commands(tokens: list[str]) -> list[str]:
    found: list[str] = []
    for index, token in enumerate(tokens):
        if token != "make" or index + 1 >= len(tokens):
            continue
        for candidate in tokens[index + 1 :]:
            if candidate.startswith("-"):
                continue
            if "=" in candidate:
                break
            if not MAKE_TARGET.fullmatch(candidate):
                break
            if not _is_placeholder(candidate):
                found.append(candidate)
    return found


def _test_paths(tokens: list[str]) -> list[str]:
    paths: list[str] = []
    for token in tokens:
        if not token.startswith("TESTS="):
            continue
        value = token.removeprefix("TESTS=")
        paths.extend(value.split())
    return paths


def _variable_names(tokens: list[str]) -> set[str]:
    """Extract Make variable names from VAR=value tokens in a command."""

    names: set[str] = set()
    for token in tokens:
        if token.startswith("-") or "=" not in token:
            continue
        key, _, _ = token.partition("=")
        if key.isidentifier():
            names.add(key)
    return names


def _check_example(
    example: CommandExample,
    tokens: list[str],
    required_vars: dict[str, set[str]],
    root: Path,
    document: Path,
) -> list[str]:
    """Return diagnostics for a single command example."""

    failures: list[str] = []
    command_targets = _commands(tokens)
    for target in command_targets:
        if target not in required_vars:
            failures.append(f"{document}:{example.line}: unknown Make target: {target}")
    if example.in_fence:
        provided_vars = _variable_names(tokens)
        for target in command_targets:
            for var in sorted(required_vars.get(target, set())):
                if var not in provided_vars:
                    failures.append(
                        f"{document}:{example.line}: "
                        f"make target {target} requires {var}"
                    )
    for selector in _test_paths(tokens):
        path = selector.split("::", 1)[0]
        if _is_placeholder(path):
            continue
        candidate = root / path
        if not path.startswith("tests/") or not candidate.is_file():
            failures.append(
                f"{document}:{example.line}: TESTS path does not exist: {path}"
            )
    return failures


def validate_documents(
    root: Path = ROOT,
    documents: tuple[Path, ...] = DEFAULT_DOCUMENTS,
) -> list[str]:
    """Return stable diagnostics for invalid Make targets, TESTS paths, or missing required variables."""

    try:
        required_vars = _make_requirements(root)
    except MakefileCatalogError as exc:
        return [str(exc)]
    failures: list[str] = []
    for relative_document in documents:
        document = (
            relative_document
            if relative_document.is_absolute()
            else root / relative_document
        )
        if not document.is_file():
            failures.append(f"{document}: document does not exist")
            continue
        for example in command_examples(document):
            try:
                tokens = shlex.split(example.text, comments=True)
            except ValueError as exc:
                failures.append(
                    f"{document}:{example.line}: cannot parse command: {exc}"
                )
                continue
            failures.extend(
                _check_example(example, tokens, required_vars, root, document)
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", nargs="*", type=Path)
    args = parser.parse_args()
    documents = tuple(args.documents) or DEFAULT_DOCUMENTS
    failures = validate_documents(documents=documents)
    if failures:
        print("Documentation command failures:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Documentation Make and TESTS examples are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
