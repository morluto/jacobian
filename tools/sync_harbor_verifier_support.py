"""Update verifier checksum labels for explicitly selected Harbor tasks.

Task support modules are intentionally owned by their task bundles. This
command updates checksum labels only for selected tasks. ``--write-support``
is an explicit migration action: it copies the task template into those same
selected tasks before refreshing their labels; it never rewrites a dataset.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPORT_TEMPLATE = ROOT / "benchmarks/templates/task/tests/verifier_support.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.tooling.harbor_suite import (  # noqa: E402
    HarborSuiteError,
    get_suite,
    select_task_refs,
    verifier_bundle_checksum_bytes,
)

_CHECKSUM = re.compile(r'jacobian\.checksum="[^"]*"')


def update(dataset: str, tasks: tuple[str, ...], *, write_support: bool = False) -> int:
    suite = get_suite(dataset)
    refs = select_task_refs(suite, tasks)
    template = SUPPORT_TEMPLATE.read_bytes() if write_support else None
    updates: list[tuple[Path, str | None, bytes | None]] = []
    for ref in refs:
        tests = ref.path / "tests"
        verifier = tests / "verifier.py"
        support = tests / "verifier_support.py"
        dockerfile = tests / "Dockerfile"
        for path in (verifier, dockerfile, support):
            if path.is_symlink() or not path.is_file():
                raise HarborSuiteError(
                    f"{path.relative_to(ROOT)}: {path.name} must be a regular file"
                )
        current_support = support.read_bytes()
        digest = verifier_bundle_checksum_bytes(
            verifier.read_bytes(), current_support if template is None else template
        )
        text = dockerfile.read_text(encoding="utf-8")
        label = f'jacobian.checksum="{digest}"'
        updated, count = _CHECKSUM.subn(label, text, count=1)
        if not count:
            updated, count = re.subn(
                r"^([ \t]*FROM[ \t]+[^\n]+)(?:\n|$)",
                rf"\1\nLABEL {label}\n",
                text,
                count=1,
                flags=re.MULTILINE | re.IGNORECASE,
            )
        if not count:
            raise HarborSuiteError(
                f"{dockerfile.relative_to(ROOT)}: no FROM line for checksum label"
            )
        updates.append(
            (
                tests,
                updated if updated != text else None,
                template if current_support != template else None,
            )
        )

    # All selected task bundles must admit the refresh before any file is changed.
    for tests, new_dockerfile, new_support in updates:
        if new_support is not None:
            (tests / "verifier_support.py").write_bytes(new_support)
        if new_dockerfile is not None:
            (tests / "Dockerfile").write_text(new_dockerfile, encoding="utf-8")
        action = "Synced support and updated" if template is not None else "Updated"
        print(f"{action} verifier checksum: {tests.parent.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument(
        "--write-support",
        action="store_true",
        help="copy the task verifier-support template into only the selected tasks",
    )
    args = parser.parse_args()
    try:
        return update(
            args.dataset,
            tuple(args.tasks),
            write_support=args.write_support,
        )
    except HarborSuiteError as exc:
        print(f"harbor verifier checksum error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
