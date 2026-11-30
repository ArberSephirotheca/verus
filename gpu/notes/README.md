# Working notes of the feasibility study

Fact sheets written on 2026-11-28, before any of the code in this tree existed, to answer one
question: can Verus be extended to verify GPU kernels, with WarpDRF as the driving example?
Each was written by an AI research agent that read one area, and says in its own header what
it read and how it labels what it verified and what it only inferred. They are background for
the decisions in `../rfcs/`. They are not maintained: where a note and the tree disagree, the
tree is right.

| Note | Area |
|---|---|
| `paper-warpdrf.md`, `paper-simt-step.md` | the two papers: definitions, conditions, examples, benchmark |
| `faial-frontend-ir.md`, `faial-subgroup-solver.md`, `faial-corpus.md` | faial-subgroup: front end and intermediate languages; the checker and its warp extension; examples, tests and evaluation documents |
| `verus-pipeline.md`, `verus-language-limits.md`, `verus-concurrency.md`, `verus-permissions.md` | Verus: architecture, pass order and where an extension can attach; which Rust features and which proof automation are supported; the concurrency machinery; ghost permissions and resources in `vstd` |
| `compiler-plan.md` | what could go into the compiler for GPU kernels; the participation pass came out of it |
| `web-prior-art.md` | other verifiers of GPU kernels |

What to keep in mind when reading them:

- **Dates and commits.** Verus is described at commit `bfffda99` (2026-11-27), faial-subgroup
  at `0403380a`; this tree is on a later Verus and measures against a later faial-subgroup
  (the commit in `../tests/kernels/*/*.expect.json`). The web sources were fetched on
  2026-11-28.
- **What was run.** The notes on the papers, on faial-subgroup and on Verus are from reading
  only. `compiler-plan.md` reports prototypes that were built and run in a clone that was not
  kept (its `[RAN]` labels). faial-subgroup has been built and run since:
  `../rfcs/0004-conformance.md` and `../tests/kernels/DISAGREEMENTS.md` hold what was
  measured, and where they and a note disagree, they are right.
- **Edited for publication.** The four Verus notes are as they were written, with paths made
  relative. The other seven were shortened: passages about the machine and the organisation
  of the study, the readers' own assessments of the two papers and of faial-subgroup, long
  quotations from other people's papers, and a section on how the work could be proposed to
  upstream Verus were removed. Section numbers were kept, so a number may be missing.
- **Paths** are relative to the root of the repository a note describes (for the Verus notes:
  to the root of the Verus repository, or to `source/` where a note says so).

One further note of the study (ways from Rust to a GPU kernel) is not part of this directory.
