"""Build snapshot evidence from Git objects. Run from the repository root."""

import ast
import csv
import io
import re
import subprocess
import tarfile
import tokenize
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# The ledger describes the tree immediately before the progress bridge refactor.
REVISION = "9dc2aaf6efe8803f1c501e2972f741dd94962c32"
OUTPUT = Path(".jacobian/invariant-audit")


def write_table(name, header, rows):
    count = 0
    with (OUTPUT / (name + ".tsv")).open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
            count += 1
    print(f"{name}: {count:,} rows")


def owner(path):
    parts = path.split("/")
    for prefix in (
        "src/jacobian/math/",
        "tests/math/",
        "src/jacobian/",
        "tests/",
        "benchmarks/",
    ):
        if path.startswith(prefix):
            return prefix + path[len(prefix) :].split("/")[0]
    return parts[0]


def commits(fix_files, pairs):
    log = subprocess.check_output(
        [
            "git",
            "log",
            REVISION,
            "--root",
            "--diff-merges=first-parent",
            "--no-renames",
            "--name-only",
            "--format=%x1e%H%x1f%P%x1f%s%x1f%b%x1d",
        ]
    ).decode(errors="replace")
    for record in log.split("\x1e")[1:]:
        metadata, names = record.split("\x1d", 1)
        sha, parents, subject, body = metadata.split("\x1f", 3)
        paths = names.strip().splitlines()
        if re.match(r"^fix(\(|:)", subject, re.I):
            signal = "fix title"
        elif re.search(
            r"\b(fix(?:ed|es)?|bug|regression|repair(?:ed)?|incorrect|broken)\b",
            subject,
            re.I,
        ):
            signal = "title cue"
        elif re.search(r"\b(bug|regression|incorrect|broken)\b", body, re.I):
            signal = "body cue"
        else:
            signal = "unclassified"
        production = sorted(
            {p for p in paths if p.startswith("src/jacobian/") and p.endswith(".py")}
        )
        if (
            signal == "fix title"
            and len(parents.split()) < 2
            and 1 <= len(production) <= 8
        ):
            fix_files.update(production)
            pairs.update(combinations(production, 2))
        yield (
            sha,
            signal,
            subject,
            len(parents.split()),
            " ".join(sorted({owner(p) for p in paths})),
            " ".join(p for p in paths if p.startswith("tests/")),
            "progress bridge reviewed"
            if sha.startswith("4d56e1728")
            else "needs review",
        )


FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPE = (*FUNCTION, ast.ClassDef, ast.Lambda)
STATE_NAMES = {
    "state",
    "stage",
    "phase",
    "mode",
    "closed",
    "pending",
    "escaped",
    "in_string",
    "finished",
    "started",
    "active",
}


def within_scope(node):
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, SCOPE):
            yield child
            yield from within_scope(child)


def class_writes(node):
    writes = defaultdict(list)
    for method in node.body:
        if isinstance(method, FUNCTION):
            for child in within_scope(method):
                if (
                    isinstance(child, ast.Attribute)
                    and isinstance(child.ctx, ast.Store)
                    and isinstance(child.value, ast.Name)
                    and child.value.id == "self"
                ):
                    writes[child.attr].append((method.name, child.lineno))
    for field, sites in sorted(writes.items()):
        if len({method for method, _ in sites}) > 1:
            yield (
                field,
                "instance writes",
                " ".join(f"{m}@{n}" for m, n in sorted(set(sites))),
            )


def local_writes(node):
    writes = defaultdict(set)
    for child in within_scope(node):
        if (
            isinstance(child, ast.Name)
            and isinstance(child.ctx, ast.Store)
            and child.id in STATE_NAMES
        ):
            writes[child.id].add(child.lineno)
    for field, sites in sorted(writes.items()):
        if len(sites) > 1:
            yield field, "local writes", " ".join(map(str, sorted(sites)))


def predicate(node):
    if isinstance(node, ast.Assert):
        return "assertion", ast.unparse(node.test)
    if isinstance(node, ast.If) and any(
        isinstance(item, ast.Raise) for item in node.body
    ):
        return "rejection guard", ast.unparse(node.test)
    if isinstance(node, FUNCTION) and any(
        ast.unparse(d).startswith(
            ("given(", "pytest.mark.property", "pytest.mark.exhaustive")
        )
        for d in node.decorator_list
    ):
        return "existing generalized test", ""
    return None


def inventory(path, node, scope, guards, machines):
    if isinstance(node, (*FUNCTION, ast.ClassDef)):
        scope = (*scope, node.name)
        writes = (
            class_writes(node) if isinstance(node, ast.ClassDef) else local_writes(node)
        )
        for row in writes:
            machines.append((path, node.lineno, ".".join(scope), *row))
    evidence = predicate(node)
    if evidence:
        guards.append((path, node.lineno, ".".join(scope), *evidence))
    for child in ast.iter_child_nodes(node):
        inventory(path, child, scope, guards, machines)


def module_metrics(path, tree, source):
    imports = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("jacobian.")
        ):
            imports.add(node.module)
        elif isinstance(node, ast.Import):
            imports.update(
                alias.name for alias in node.names if alias.name.startswith("jacobian.")
            )
    return (
        path,
        len(source.splitlines()),
        sum(isinstance(n, FUNCTION) for n in tree.body),
        len(imports),
        " ".join(sorted(imports)),
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fix_files, pairs = Counter(), Counter()
    write_table(
        "history",
        (
            "commit",
            "discovery_signal",
            "subject",
            "parents",
            "touched_owners",
            "historical_test_paths",
            "review",
        ),
        commits(fix_files, pairs),
    )
    write_table(
        "cochanges",
        ("file_a", "file_b", "joint_fixes", "fixes_touching_a", "fixes_touching_b"),
        (
            (a, b, count, fix_files[a], fix_files[b])
            for (a, b), count in pairs.most_common()
            if count >= 2
        ),
    )
    guards, machines, files, modules = [], [], [], []
    with subprocess.Popen(["git", "archive", REVISION], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for entry in archive:
                if not entry.isfile():
                    continue
                path = entry.name
                status = "manual review"
                if path.endswith(".py"):
                    data = archive.extractfile(entry).read()
                    try:
                        source = data.decode(
                            tokenize.detect_encoding(io.BytesIO(data).readline)[0]
                        )
                        tree = ast.parse(source)
                    except (ValueError, SyntaxError) as error:
                        status = f"parse skipped: {error}"
                    else:
                        inventory(path, tree, (), guards, machines)
                        if path.startswith("src/jacobian/"):
                            modules.append(module_metrics(path, tree, source))
                        status = "AST scanned"
                files.append((path, owner(path), status))
        if proc.wait():
            raise RuntimeError("git archive failed")
    write_table("files", ("path", "owner", "scan"), files)
    write_table(
        "invariants", ("path", "line", "scope", "evidence", "predicate"), guards
    )
    write_table(
        "state-candidates",
        ("path", "line", "scope", "field", "evidence", "write_sites"),
        machines,
    )
    write_table(
        "modules",
        (
            "path",
            "lines",
            "top_level_functions",
            "import_count",
            "absolute_internal_imports",
        ),
        sorted(modules, key=lambda row: (-row[1], row[0])),
    )
    print(REVISION, Counter(row[-1] for row in files))


if __name__ == "__main__":
    main()
