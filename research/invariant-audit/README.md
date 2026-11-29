# Historical fixes and invariant inventory

The snapshot is `9dc2aaf6efe8803f1c501e2972f741dd94962c32`. The audit covers
the 4,734 commits reachable from that revision, including merge ancestors, and
all 8,472 tracked files in its tree. Its first completed review covered the
worker-to-MCP progress slot. The [subsystem review record](subsystems.md)
tracks subsequent controls, proofs and remaining coverage.

## Read the inventory

From the repository root, run `uv run --locked python research/invariant-audit/inventory.py`.
It reads the pinned Git objects, so later changes to the worktree do not shift
line numbers. It writes six tab-separated tables to `.jacobian/invariant-audit/`.

| File | Contents | How to use it |
| --- | --- | --- |
| `history.tsv` | One row per commit, subject, changed owners, historical test paths, review status | Open the diff for a candidate. Identify the failing observable and its present owner. Merge rows show changes relative to their first parent. |
| `files.tsv` | Every file with its owner and scan status | Filter on `manual review` for shell, configuration, native code, schemas and other files outside the Python scan. |
| `invariants.tsv` | 62,333 source locations with scope and evidence | Inspect the predicate in context. A rejection guard gives the condition for rejection. An assertion in a test may describe only its fixture. |
| `state-candidates.tsv` | 160 field or local-variable candidates with their write sites | Read the surrounding operations to decide whether the variable models a lifecycle, an algorithm's partial result, or ordinary data. Several rows may belong to the same machine. |
| `modules.tsv` | All 2,156 production Python modules, with line count, top-level function count and absolute internal imports | Sort by size and inspect whether the functions have different reasons to change. Relative and dynamic imports require inspection. |
| `cochanges.tsv` | 117 production file pairs changed together in at least two small historical fixes | Compare joint changes to each file's individual fix count, then inspect the diffs. Counts use non-merge fix-title commits touching one to eight production Python files and preserve historical paths. |

Of the commit **subjects**, 1,121 start with a conventional fix prefix. Another
231 have a title keyword and 105 have a body keyword. The remaining 3,277 are
in the table for manual classification. One bug can span several commits, and
a squash commit can contain several bugs. The keyword search also picks up
expressions such as “fixed subspace.” Test paths record files touched by the
historical commit. Checking whether a current property detects that bug requires
running it against a failing revision or a documented equivalent control.

The Python scan parsed 4,783 files and left 3,689 other files for manual
review. It found 43,150 assertions, 19,149 explicit rejection guards and 34
directly decorated generalized-test functions. It indexes field assignments
from multiple methods and repeated assignments to a short list of lifecycle-like
local names. In-place collection updates, state distributed across modules or
processes, external protocol rules, module-level test marks, and mathematical
facts used without a guard require further review.

## Reviewed progress bridge

Fix `4d56e1728` suppressed equal counters. On its parent `bb11d9815`, report
the sequence `0, 2, 2, 1` before starting delivery and give each report its
position as a message. The old bridge delivers counter 2 with message `"2"`.
The first report at that counter supplied message `"1"`. Distinguishing the
metadata catches the bug even when coalescing produces just one notification.

The generalized test runs the real worker-thread bridge with arbitrary prefixes
and concurrent reports, drains on close, and checks the delivered counters and
their metadata against the input history. The implementation has explicit idle,
pending and closed states. The four-row table distinguishes a closed slot with a
final update from an empty closed slot. The inductive argument also states the
single-pump and transport-completion assumptions.
[State table and proof](../../docs/explanation/mcp-progress.md) ·
[Production bridge](../../src/jacobian/mcp/progress.py) ·
[Property and transport tests](../../tests/mcp/test_progress.py)

Run `uv run --locked python research/invariant-audit/prove_progress.py` to check
the abstract transition table with Z3. It checks initialization and all twelve
state/action pairs over unbounded integer counters and metadata identifiers.
The hand-written model establishes safety at the lock boundary. The Python
tests exercise implementation and delivery behavior.

## Coupling removed from MCP invocation

At the snapshot, both entry points separately authorized the request, obtained
the cancellation signal, installed progress delivery, entered error handling and
called dispatch. Direct tools imported private handlers from the module that
defined the other entry point. The progress pump accepted a complete SDK request
context although it used just one method.

Both entry points now pass their result projector to one MCP invocation
boundary. The fixed tool uses the serving catalog and the existing native result
projector. Direct tools retain their registration catalog, output aliases and
canonical text encoding. The boundary obtains request state and cancellation
once, authorizes before dispatch, and translates typed exceptions where they
cross into MCP. The progress module depends only on a synchronous worker
function and an asynchronous notification callback. The generic tools module
went from 511 lines to 149 lines.
[Invocation boundary](../../src/jacobian/mcp/invocation.py) ·
[Direct tools](../../src/jacobian/mcp/direct_tools.py)

The MCP timeout suites previously ran 150 combinations across deadline
inheritance, VF2 and chromatic-worker timeouts. Eight transport cases now
exercise both entry points, including a deadline bound before the SDK client
starts, presence and omission of configured wall time, and distinct caller,
operation and backend ownership. The original deadline and worker-stage
matrices remain in their dispatch and process suites. Transport tests now pass
the enclosing request context through the live SDK instead of monkeypatching
the dispatch imports in each handler.
[Dispatch inheritance tests](../../tests/dispatch/test_deadline_inheritance.py) ·
[VF2 owner matrix](../../tests/dispatch/test_vf2_timeout_ownership.py) ·
[Chromatic worker matrix](../../tests/process/test_chromatic_timeout_context.py)

Two repository-wide signals illustrate where a closer review would pay off.
At the snapshot, modular-form basis construction occupies 3,708 lines across
64 top-level functions. The historical finite-field operations and values files
changed together in seven small fixes, out of fifteen touching operations and
thirteen touching values. Both are candidates for reading the mathematical
ownership boundaries before moving code.

## Selected open leads

| Owner | Evidence at the snapshot | Property or review decision |
| --- | --- | --- |
| Request deadlines | `454e65dd6`, `9fdf147f6`, `tests/dispatch/test_timeout_provenance.py`, `tests/dispatch/test_operation_phase_leases.py` | Vary start, outer deadline, inner wall and observation time. At a late checkpoint the earliest bound owns the timeout, with the outer owner winning ties. A lease must leave both reserves inside its effective deadline. Existing tests enumerate examples. |
| Cancellation | `851921b48`, `bb11d9815`, `tests/dispatch/test_request_cancellation.py` | Vary which signals are bound, their truthiness and their set bits. Observe the effective signal through nested scope entry and exit. Process-tree teardown needs its own observable. |
| Bounded worker dialogue | `src/jacobian/process.py`, `tests/process/test_bounded_worker_dialogue.py` | Scope lifetime, pipe EOF and the first recorded failure are independent facts. Write sites identify where to check which failures escape the callback and when an escaped handle becomes unusable. |
| Boolean Fourier pullback | `src/jacobian/math/analysis/boolean/fourier/_pullback.py` | The local named `phase` accumulates parity with XOR. Its two values already have a mathematical interpretation. A lifecycle enum would obscure the arithmetic. |
| Exact-cover search | `src/jacobian/math/combinatorics/_exact_cover_kernel.py` | Search and splitting already use an explicit search state. The semantic invariant to audit is whether the saved frontier partitions the unresolved search space. |
