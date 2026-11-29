"""Project Z3's clausal proof DAG onto ordered unit propagation hints."""

from collections.abc import Iterator
from ctypes import PyDLL, c_uint
from importlib.resources import as_file, files
from pathlib import Path
from sys import platform
from typing import Any, BinaryIO, cast

from z3 import z3consts, z3types  # type: ignore[attr-defined]

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationResourceExhaustedError,
    OperationWorkLedger,
    request_checkpoint,
)
from jacobian.math.logic._rup_hints import (
    PROOF_ADDITION_LIMIT,
    PROOF_BYTE_LIMIT,
    clause_mask,
    literal_bit,
    opposite_unit,
)

_ASSERTED = z3consts.Z3_OP_PR_ASSERTED
_HYPOTHESIS = z3consts.Z3_OP_PR_HYPOTHESIS
_LEMMA = z3consts.Z3_OP_PR_LEMMA
_REWRITE = z3consts.Z3_OP_PR_MODUS_PONENS
_RESOLVE = z3consts.Z3_OP_PR_UNIT_RESOLUTION
_AST_INDEX_LIMIT = 8_000_000
_PROJECTION_WORK_LIMIT = 100_000_000


def _proof_queries() -> PyDLL:
    """Bind the AST queries in the installed Z3 wheel."""
    extension = {"darwin": "dylib", "win32": "dll", "cygwin": "dll"}.get(platform, "so")
    resource = files("z3").joinpath("lib", f"libz3.{extension}")
    try:
        with as_file(resource) as path:
            api = PyDLL(str(path))
    except OSError as exc:
        raise OperationBackendError(BackendFailureReason.INITIALIZATION) from exc

    # Keep the GIL during these short read-only queries. This adapter
    # traverses solver-owned ASTs and never receives pointers from a frame.
    context, ast, declaration = z3types.ContextObj, z3types.Ast, z3types.FuncDecl
    for function, returns, parameters in (
        (api.Z3_get_ast_id, c_uint, (context, ast)),
        (api.Z3_get_app_arg, ast, (context, ast, c_uint)),
        (api.Z3_get_app_decl, declaration, (context, ast)),
        (api.Z3_get_decl_kind, c_uint, (context, declaration)),
        (api.Z3_get_app_num_args, c_uint, (context, ast)),
    ):
        function.restype = returns
        function.argtypes = parameters
    return api


class _Projection:
    def __init__(
        self, proof: Any, atoms: tuple[Any, ...], clauses: tuple[tuple[int, ...], ...]
    ) -> None:
        # These borrowed Z3 AST pointers stay alive through the native proof.
        self._proof = proof
        self._context = self._proof.ctx_ref()
        self._root = self._proof.as_ast()
        self._api = _proof_queries()
        self._axis = {atom.get_id(): index for index, atom in enumerate(atoms, 1)}
        self._available = [0, *(clause_mask(clause) for clause in clauses)]
        self._indices = {
            mask: index for index, mask in enumerate(self._available[1:], 1)
        }
        self._references: dict[int, int] = {}
        self._hypotheses: dict[int, int] = {}
        self._source_count = len(clauses)
        self._proof_bytes = 0
        self._work = OperationWorkLedger(_PROJECTION_WORK_LIMIT)

    def _child(self, node: Any, index: int) -> Any:
        return self._api.Z3_get_app_arg(self._context, node, index)

    def _kind(self, node: Any) -> int:
        declaration = self._api.Z3_get_app_decl(self._context, node)
        return cast(int, self._api.Z3_get_decl_kind(self._context, declaration))

    def _arity(self, node: Any) -> int:
        return cast(int, self._api.Z3_get_app_num_args(self._context, node))

    def _clause(self, formula: Any) -> tuple[int, ...]:
        literals = set()
        pending = [formula]
        while pending:
            self._work.charge()
            atom = pending.pop()
            index = self._axis.get(self._api.Z3_get_ast_id(self._context, atom))
            if index is not None:
                literals.add(index)
                continue
            kind = self._kind(atom)
            if kind == z3consts.Z3_OP_NOT:
                variable = self._child(atom, 0)
                negative = self._axis.get(
                    self._api.Z3_get_ast_id(self._context, variable)
                )
                if negative is None:
                    raise ValueError("nonliteral negation in a clausal proof")
                literals.add(-negative)
            elif kind == z3consts.Z3_OP_OR:
                arity = self._arity(atom)
                self._work.charge(arity)
                pending.extend(self._child(atom, index) for index in range(arity))
            elif kind != z3consts.Z3_OP_FALSE:
                raise ValueError("a proof formula is outside the clausal fragment")
        if len(literals) != len({abs(literal) for literal in literals}):
            raise ValueError("a proof clause contains opposing literals")
        return tuple(sorted(literals))

    def _lemmas(self) -> Iterator[Any]:
        """Walk dependencies in postorder without expanding shared subproofs."""
        visited = bytearray(4096)
        pending = [(self._root, False)]
        steps = 0
        while pending:
            self._work.charge()
            steps += 1
            if steps % 4096 == 0:
                request_checkpoint("during clausal proof projection")
            node, children_visited = pending.pop()
            if children_visited:
                yield node
                continue
            index = self._api.Z3_get_ast_id(self._context, node)
            if index >= len(visited):
                if index >= _AST_INDEX_LIMIT:
                    raise OperationResourceExhaustedError(ExecutionResource.WORK)
                grown = min(_AST_INDEX_LIMIT, max(index + 1, 2 * len(visited)))
                visited.extend(bytearray(grown - len(visited)))
            if visited[index]:
                continue
            visited[index] = 1
            kind = self._kind(node)
            if kind == _LEMMA:
                pending.append((node, True))
                pending.append((self._child(node, 0), False))
            elif kind == _RESOLVE:
                arity = self._arity(node) - 1
                self._work.charge(arity)
                pending.extend(
                    (self._child(node, offset), False) for offset in range(arity)
                )
            elif kind == _REWRITE:
                pending.append((self._child(node, 0), False))
            elif kind not in (_ASSERTED, _HYPOTHESIS):
                raise ValueError("unrecognized rule in a clausal proof")

    def _source_reference(self, node: Any) -> int:
        mask = clause_mask(self._clause(self._child(node, 0)))
        index = self._indices.get(mask)
        if index is None or index > self._source_count:
            raise ValueError("asserted proof clause is absent from the source")
        self._references[node.value] = index
        return index

    def _require_hypothesis(self, node: Any, assigned: int) -> None:
        bit = self._hypotheses.get(node.value)
        if bit is None:
            clause = self._clause(self._child(node, 0))
            if len(clause) != 1:
                raise ValueError("non-unit hypothesis in a clausal proof")
            bit = literal_bit(clause[0])
            self._hypotheses[node.value] = bit
        if not bit & assigned:
            raise ValueError("proof uses a hypothesis outside its claimed clause")

    def _origin(self, node: Any, assigned: int) -> tuple[int | None, list[Any]]:
        """Collect the unit premises, working back to an axiom or proven lemma."""
        units: list[Any] = []
        while True:
            self._work.charge()
            reference = self._references.get(node.value)
            if reference is not None:
                return reference, units
            if node.value in self._hypotheses:
                self._require_hypothesis(node, assigned)
                return None, units
            kind = self._kind(node)
            if kind == _RESOLVE:
                arity = self._arity(node) - 1
                self._work.charge(arity)
                # Stack order replays the inner resolution premises first.
                units.extend(
                    self._child(node, offset) for offset in range(arity - 1, 0, -1)
                )
                node = self._child(node, 0)
            elif kind == _REWRITE:
                # The checker sees the original clause and recomputes its
                # implications. A rewrite cannot supply a new axiom.
                node = self._child(node, 0)
            elif kind == _ASSERTED:
                return self._source_reference(node), units
            elif kind == _HYPOTHESIS:
                self._require_hypothesis(node, assigned)
                return None, units
            else:
                raise ValueError("local proof uses an unavailable premise")

    def _hints(self, goal: Any, target: tuple[int, ...]) -> list[int]:
        assigned = clause_mask(-literal for literal in target)
        falsified = clause_mask(target)
        pending: list[Any] = [goal]
        seen: set[int] = set()
        hints = []
        reference: int | None
        while pending:
            self._work.charge()
            node = pending.pop()
            if isinstance(node, int):
                reference = node
            else:
                if node.value in seen:
                    continue
                seen.add(node.value)
                reference, units = self._origin(node, assigned)
                if units:
                    if reference is not None:
                        pending.append(reference)
                    pending.extend(units)
                    continue
            if reference is None:
                continue
            clause = self._available[reference]
            if clause & assigned:
                continue
            unit = clause & ~falsified
            if unit & (unit - 1):
                raise ValueError(
                    "a projected hint is not unit under the current assumptions"
                )
            hints.append(reference)
            if not unit:
                return hints
            assigned |= unit
            falsified |= opposite_unit(unit)
        raise ValueError("projected proof never produces a contradiction")

    def _emit(self, stream: BinaryIO, target: tuple[int, ...], hints: list[int]) -> int:
        index = len(self._available)
        if index - self._source_count > PROOF_ADDITION_LIMIT:
            raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
        row = (" ".join(map(str, (*target, 0, *hints, 0))) + "\n").encode("ascii")
        self._proof_bytes += len(row)
        if self._proof_bytes > PROOF_BYTE_LIMIT:
            raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
        stream.write(row)
        mask = clause_mask(target)
        self._available.append(mask)
        self._indices[mask] = index
        return index

    def write(self, stream: BinaryIO) -> None:
        for lemma in self._lemmas():
            request_checkpoint("during clausal proof projection")
            target = self._clause(self._child(lemma, 1))
            if not target:
                self._emit(stream, target, self._hints(self._child(lemma, 0), target))
                return
            reference = self._indices.get(clause_mask(target))
            if reference is None:
                reference = self._emit(
                    stream, target, self._hints(self._child(lemma, 0), target)
                )
            self._references[lemma.value] = reference
        self._emit(stream, (), self._hints(self._root, ()))


def write_refutation(
    proof: Any,
    atoms: tuple[Any, ...],
    clauses: tuple[tuple[int, ...], ...],
    path: Path,
) -> None:
    """Write a bounded proof whose hints are independently replayed by the parent."""
    with path.open("wb") as stream:
        _Projection(proof, atoms, clauses).write(stream)
