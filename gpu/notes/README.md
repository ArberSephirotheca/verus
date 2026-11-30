# Working notes of the feasibility study: Verus

Fact sheets written on 2026-11-28, before any of the code in this tree existed, to answer one
question: can Verus be extended to verify GPU kernels, with WarpDRF as the driving example?
Each was written by an AI research agent that read one area of the Verus repository, and
says in its own header what it read and how it labels what it verified and what it only
inferred. Nothing in them was built or run. They are kept as they were, as background for
the decisions in `../rfcs/`. They are not maintained: where a note and the tree disagree,
the tree is right.

| Note | Area |
|---|---|
| `verus-pipeline.md` | architecture, pass order, where an extension can attach |
| `verus-language-limits.md` | which Rust features and which proof automation are supported; what index-arithmetic obligations cost |
| `verus-concurrency.md` | the concurrency machinery: threads, invariants, atomics, VerusSync |
| `verus-permissions.md` | ghost permissions and resources in `vstd` |

Verus is described at commit `bfffda99` (2026-11-27); this tree is on a later one. Paths are
relative to the root of the Verus repository, or to `source/` where a note says so.

The study produced further notes (the two papers, faial-subgroup's internals, prior art, a
plan for the compiler side). They are not part of this directory.
