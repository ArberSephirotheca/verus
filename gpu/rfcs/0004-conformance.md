# RFC 0004: measuring the port against the original

Status: draft, for review.

## The idea

One executable contract that every version of the port must pass, with expected results that
come from running the original faial-subgroup. Borrowed from how Apache OpenDAL keeps fifty
storage back ends honest: behaviour tests selected by declared capability, expected behaviour
reproduced against the real service, "unsupported" always an explicit error.

## A case

A case is one kernel in the kernel syntax, `gpu/tests/kernels/<capability>/<name>.rs`, with
a header:

```rust
//@ launch: --block-dim 64 --grid-dim 1
//@ expect: drf
```

From it the tools produce:

1. **The CUDA twin**: `gpu-kernel emit-cuda` prints the same kernel as CUDA C. Printing is
   syntax-directed, statement by statement; it does not go through the inference.
2. **The reference verdict**: the pinned faial-subgroup on the twin (`drf`, `racy`,
   `unsupported`).
3. **The reference protocol**: `faial-drf --export-protocol` on the twin.
4. **Our verdict**: Verus on the kernel (`verifies`, or `rejected` with the obligation that
   failed, or `unsupported` with the capability).
5. **Our protocol**: `gpu-kernel emit-protocol`, the inferred sites and schedules.

## What is compared

**Verdicts.** `drf` must verify. `racy` must be rejected at a race obligation.
`unsupported` by us is allowed only for a capability the suite lists as not yet supported.
The header's `expect` is a copy of the reference verdict, written by the tool that ran the
reference (`gpu/tools/oracle.py --record`), never by hand.

**Protocols, by execution.** Both protocols are run on a few small concrete launches
(`gpu/tools/events.py`): every thread's accesses are enumerated as events
`(block, thread, block phase, buffer, index, read|write)`. The two event sets must be equal.
This compares what the inference concluded with what the original's inference concluded,
without comparing formulas textually. A case with unknown values is compared on the events
whose index both sides know.

The comparison of protocols is what makes a step of the port checkable on its own: the
inference can be validated before any race proof exists.

## Protocol format of the port

`gpu-kernel emit-protocol` writes JSON. Expressions use the node shapes of faial-subgroup's
`faial-protocol` export (`documentation/protocol-json.md` there), so one evaluator reads both.

```json
{ "format": "verus-gpu-protocol", "version": 1,
  "kernels": [ {
    "name": "saxpy",
    "params": [ { "name": "n", "type": "u32" } ],
    "buffers": [ { "name": "y", "shared": false, "len": null } ],
    "sites": [ {
      "id": 0, "mode": "write", "buffer": "y",
      "index": NEXP | null,
      "guard": [ BEXP, ... ],
      "binders": [ { "name": "j", "lower": NEXP, "upper": NEXP } ],
      "block_phase": NEXP, "warp_phase": NEXP,
      "line": 12 } ],
    "block_events": SCHED, "warp_events": SCHED } ] }
```

`index: null` means any cell. A binder ranges over `lower <= name < upper`. Variables are
`{ "kind": "var", "var": { "name": N, "var_kind": K } }` with `var_kind` one of
`kernel-parameter`, `gpu-runtime` (`threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x`),
`loop-variable`. `SCHED` is a list of `{ "kind": "sync" | "warp-sync" | "shfl" | "shfl-xor" |
"reduce" }`, `{ "kind": "if", "cond": BEXP, "then": SCHED, "else": SCHED }` and
`{ "kind": "loop", "var": N, "lower": NEXP, "upper": NEXP, "body": SCHED }`.

## Tiers

| Tier | When | What |
|---|---|---|
| fast (`gpu/ci/fast.sh`) | every change | unit tests of `gpu_kernel`; every kernel-syntax case: our verdict against the recorded `expect`, our protocol against the recorded reference events |
| full (`gpu/ci/full.sh`) | nightly, and before a rebase is accepted | fast tier; re-run the reference and compare with what is recorded; the 121 hand-encoded kernels; the participation tests; the audit reproductions |
| latest-Verus | nightly | rebase the branch on upstream `main` in a scratch worktree, build, full tier |

The fast tier does not need OCaml: reference verdicts and events are recorded in the tree
(`*.expect.json` next to each case) with the commit of the reference that produced them.

## Disagreements

When the port and the reference disagree, the case stays as it is and an entry goes into
`gpu/tests/kernels/DISAGREEMENTS.md`: the case, both results, and a classification: bug in
the port, bug in the reference, or intended difference (with the reason, for example Rust's
checked arithmetic against C's wrap-around). Only the maintainer closes an entry as
"intended".
