# RFC 0004: measuring the port against the original

Status: draft, implemented (`gpu/tools/conform.py`, `oracle.py`, `events.py`, `gpu/ci/`), for
review.

## The idea

One executable contract that every version of the port must pass, with expected results that
come from running the original faial-subgroup. Borrowed from how Apache OpenDAL keeps fifty
storage back ends honest: behaviour tests selected by declared capability, expected behaviour
reproduced against the real service, "unsupported" always an explicit error.

## A case

A case is one kernel in the kernel syntax, `gpu/tests/kernels/<capability>/<name>.rs`, listed
in `items.txt` with the verdict Verus must give. Next to it the tools keep two files:

| File | What | Written by |
|---|---|---|
| `<name>.cu` | **the twin**: the same kernel as CUDA C. Printed statement by statement (`gpu-kernel emit-cuda`); it does not go through the inference. A clause of the launch contract becomes an `__assume` over 64-bit values; a clause about a buffer's length has no C form and becomes a comment | `conform.py record` |
| `<name>.expect.json` | **the record**: the commit and flags of the reference, its verdict class, and the access events of its protocol on a few concrete launches | `conform.py record` |

Directives in the case file:

```
//@ oracle: --subgroup-size=32 --block-dim=32      flags for the reference
//@ events: --block-dim 4 --grid-dim 2 --param n=5 a launch to compare the protocols on
```

Without `//@ oracle:` the reference runs with `--all-dims --all-levels`: every launch shape
the twin's `__assume`s allow, threads of one block and blocks of one grid, which is what the
port proves. The warp cases use the flags of the reference's own tests. Without `//@ events:`
there are three small launches with every scalar parameter set to one small value.

## What is compared

**Verdicts**, in classes. The reference is two tools of faial-subgroup run on the same twin:
`faial-drf` (memory; with `--subgroup-size` also participation in warp collectives) and
`faial-sync` (barrier divergence: does every thread of a block reach every block barrier).

| Class | Reference | Port |
|---|---|---|
| `drf` | `faial-drf` proved race freedom (on the subgroup route: and complete participation) and `faial-sync` found no divergence | Verus verifies the kernel |
| `racy` | `faial-drf` found a data race | a pair of accesses is reported as a data race |
| `nonuniform` | memory is race free and participation fails: in the subgroup report, or `faial-sync` found a divergence | a barrier or collective under a guard that is not uniform |
| `unsupported` | the tool declined the kernel | the kernel syntax rejects a construct by name |
| `no-accesses` | the kernel has no memory access: nothing was checked | (not a class of the port) |
| `other` | (not a class of the reference) | only obligations the reference does not have fail: bounds, the launch contract at a host call, overflow, a zero step |
| `error` | time-out, vacuous precondition, front-end failure | |

The two agree when the classes are equal, when the port's is `other` (it checks more), or
when the reference's is `no-accesses`. `unsupported` on the port's side is reported as such
and allowed for a capability that `CAPABILITIES.md` lists as not there yet. Anything else is
a disagreement.

**Protocols, by execution.** Both protocols are run on the recorded launches
(`gpu/tools/events.py`): every thread's accesses are enumerated as events
`(block, thread, block phase, buffer, index, read|write)`; an index the protocol does not
know is `?`. The two event sets must be equal. This compares what the port's inference
concluded with what the original's concluded, without comparing formulas textually, and it
makes the inference checkable before any race proof exists.

Both protocols can name a value loaded from an array the kernel never writes (the
reference's `read` node, the port's `load`), and indices, conditions and loop bounds may
depend on it. For the execution such a cell gets a concrete value from a **memory image**:
a fixed pseudo-random small number that depends on the array, the index and the launch
dimensions, the same for both sides. It stands for one arbitrary content of memory; the
launches of a case see different contents.

A value loaded from an array the kernel writes is unknown on both sides. The reference names
it by the number of stores to the array that precede the load in the program text, the port
(where it names it at all: where a barrier or a collective depends on it) by the phase of the
load; the two keys cannot be matched, so no concrete value is given. The rules are the same
for both readers: an index that depends on such a value is "?", a condition on it may hold or
not, and an access after a barrier under such a condition is listed once for each phase it may
be in.

## Protocol format of the port

`gpu-kernel emit-protocol` writes JSON, format `verus-gpu-protocol` version 1. Expressions
use the node shapes of faial-subgroup's `faial-protocol` export
(`documentation/protocol-json.md` there), with these differences: arithmetic is over
mathematical integers (no `signed` field, no `convert` node; `div` and `mod` are Euclidean),
and wrapping operations are `{"kind": "call", "name": "wrapping_add" | "wrapping_sub" |
"wrapping_mul", "bits": N, "args": [..]}`. A value loaded from a buffer the kernel never
stores to is `{"kind": "load", "array": NAME, "index": NEXP}`; a value loaded from any other
buffer, where the port names it, has in addition `"scope": "block" | "warp"`, `"block_phase":
NEXP` and, for the warp, `"warp_phase": NEXP`.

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

`index: null` means any cell. A binder ranges over `lower <= name < upper`; for the
iteration count of a loop with a step, `upper` is a value the count stays below and the
guard says which iterations exist. Variables are `{ "kind": "var", "var": { "name": N,
"var_kind": K } }` with `K` one of `kernel-parameter`, `gpu-runtime` (`threadIdx.x`,
`blockIdx.x`, `blockDim.x`, `gridDim.x`), `loop-variable`. `SCHED` is a list of events
(`sync`, `warp-sync`, `shfl`, `shfl-xor`, `reduce`), branches (`if`) and loops (`loop`); it
is exported for reading and not compared yet.

## Tiers

| Tier | When | What |
|---|---|---|
| fast (`gpu/ci/fast.sh`, about 4 minutes) | every change | unit tests of `gpu_kernel`; self-test of the event evaluator; every kernel-syntax case (verdict and blamed obligation); `conform.py check`: twins up to date, verdict classes and protocol events against the **recorded** reference; `tamper.py`: expansions edited the way a wrong inference would be are rejected by the model; the example under `gpu/examples` verifies |
| full (`gpu/ci/full.sh`) | nightly, and before a rebase is accepted | fast tier; `conform.py verify-record`: the reference is run again and compared with the record; `conform.py benchmark --check`: the result columns of `BENCHMARK.md` are today's; the hand-encoded kernels against the model; the participation tests; the audit reproductions |
| latest-Verus (`gpu/ci/latest-verus.sh`) | nightly | fetch upstream `main`, rebase a copy of the branch on it in a scratch worktree, build, full tier; the branch itself is not touched |

The fast tier needs no OCaml: what the reference said is in the tree, with the commit that
said it. Nothing is hosted: the tiers are scripts, to be wired to whatever runs them.

## Disagreements

When the port and the reference disagree, the case stays as it is and a row goes into
`gpu/tests/kernels/DISAGREEMENTS.md`: the case, both results, and a proposed classification:
bug in the port, bug or limitation of the reference, or intended difference with its reason.
`conform.py check` reports a listed disagreement as `LISTED` and fails on an unlisted one.
Only the maintainer closes a row as intended.

## Limits of this measurement

- Of the 87 cases, 19 were written after the reference's own examples (`faial/`), the rest
  for the port. The reference has 439 example files; most of them exercise its C front end
  (pointers, records, templates, casts), which has no counterpart here. Agreement on these
  cases says the port and the reference agree where someone thought to look.
- The twin is the port's own printing of the kernel. A mistake in the printer that changes
  the kernel's meaning would make the comparison meaningless for that case; the twins are
  short and are kept in the tree to be read.
- The events are compared on small launches only, and only block phases; warp phases and
  the schedules are not compared. Where they depend on loaded values, they are compared
  under one content of memory per launch; where they depend on a value loaded from a buffer
  the kernel stores to, both sides list what may happen, which is a weaker comparison.
- Participation is compared as a verdict only (`faial-sync` says "divergent" or not); the
  inferred schedules are not compared with anything of the reference.
