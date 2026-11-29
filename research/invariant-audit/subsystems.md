# Subsystem review evidence

The catalog run at `f693b76a6` covered 1,791 published operations across 33
mathematical owners. The check validates each published input and output schema,
then checks each embedded example at its schema location and each available
dispatch result against its public output schema. Of 5,308 field-example
annotations, ten failed across six operations. Three declarations supplied the
incorrect examples. Five Singular operations and one factorization worker
require specialized runtimes for invocation. Their schemas can be checked
before invoking those runtimes. [Catalog change](https://github.com/morluto/jacobian/pull/4584)

| Owner | Historical control or counterexample | Evidence and scope |
| --- | --- | --- |
| Request execution and graph workers | An enclosing deadline was attributed to the local wall. VF2 could return a checked witness after its own wall expired. | Three finite cutoff ranks suffice to represent every ordering with ties among the outer, previously bound and local deadlines. The check exhausts all 144 rank and owner assignments and tests expiration before and after witness validation. A separate property exercises nested cancellation scopes. [Execution change](https://github.com/morluto/jacobian/pull/4585) |
| Strict JSON and CLI | The decoder accepted an escaped lone surrogate as a key. Its own encoder then raised a raw Unicode exception. | An independent UTF-16 decoder classifies generated escape sequences. Keys, values, valid surrogate pairs, and inline and file CLI input have regressions. [Codec change](https://github.com/morluto/jacobian/pull/4586) |
| npm setup | Reordering two fields in a current registration triggered a rewrite that could erase its comments. | All 26 field orders of the two JSONC registration shapes preserve the input. Sixteen Codex table cases check neighboring comments and idempotence. [Setup change](https://github.com/morluto/jacobian/pull/4587) |
| Benchmark verification | The parent of `a110c68f9` rounded `9007199254740993.0` down, admitted `200000000000000001e-17` as an integer, and rejected `1e999`. | The public submission loader checks 72 integral encodings and 36 nonintegral neighbors. The Steiner triple system verifier retains one alternate-label replay after pruning its identical duplicate. [Verifier tests](https://github.com/morluto/jacobian/pull/4588) |
| Generalized exact cover | Search and shard splitting replayed the same traversal in two places. An internal result allowed a witness and a frontier on the same status. | Distinct terminal types and one traversal serve both callers. Subset enumeration independently checks continuation on all 64 families of primary-bearing rows on two primary and one secondary items. [Exact-cover change](https://github.com/morluto/jacobian/pull/4589) |
| Repository command runner | Removing the Lean feasibility spike in `0ff90ee22` removed the last operational callers of the interactive subprocess runner. | The tracked tree and Git history identify its two remaining test callers. The active bounded command runner retains its process, streaming and cleanup tests. [Tooling cleanup](https://github.com/morluto/jacobian/pull/4590) |
| Deployment smoke | A timeout wrapped in 1,500 exception groups raised a recursion error before the probe produced its retry exit code. | Every length-one through length-three sequence of four failure types is checked in two groupings. A separate case exceeds the interpreter recursion limit. [Smoke change](https://github.com/morluto/jacobian/pull/4591) |
| FLINT precision context | A shorter backend-owned deadline timed out while acquiring precision and reported an operation wall. | The cutoff and stage test covers 45 combinations. The owner suite also exercises real Arb precision under lock contention and restoration after failure. [FLINT change](https://github.com/morluto/jacobian/pull/4592) |
| Dispatch input ownership | Clearing the caller's extended-GCD argument after computing the correct answer left the result schema valid and damaged the caller's next computation. | A mutation control exercised the new assertion. All 1,870 locally executable advertised calls preserved their submitted JSON. [Input ownership change](https://github.com/morluto/jacobian/pull/4594) |
| Rational functions and differential geometry | The coprimality host accepted both success carrying a failure location and failure before the worker inspected any candidates. | Success consumes the whole batch. Failure identifies the last inspected candidate in a nonempty prefix. The real worker checks all four outcomes on a three-component batch. The decoder also rejects malformed replies. [Coprimality change](https://github.com/morluto/jacobian/pull/4595) |
| Shared digest and exact-cover shards | Draft 2020-12 accepted a valid SHA-256 digest followed by a newline. Native validation rejected it. | The prefix and hex body consume 71 characters, so a 71-character maximum excludes every trailing terminator. The property varies every character of a real digest and checks the shard schema and decoder against a separate ASCII grammar. [Digest change](https://github.com/morluto/jacobian/pull/4597) |
| Native model projection | On the parent of `f64c7bb3d`, projecting an opaque scalar accessed its `__class__` property in all eight combinations of scalar or scalar union, nullable or required type, and presence or absence of a default. | Replaying those combinations preserved scalar identity without accessing metadata on the fixed implementation. The existing generalized regression covers all eight combinations. [Projection regression](../../tests/math/canonical/test_owned_containers.py) |

## Open coverage

The catalog check crosses every mathematical owner at its publication boundary.
A proof of an operation's defining mathematical postcondition needs an
operation-specific oracle or argument. An example's schema conformance alone
cannot establish it. The historical commit and state inventories still contain
unclassified candidates, including model construction, parser state, numerical
admission, backend adapters and cross-process protocols. The finite proofs above
apply to the stated orderings and domains.
