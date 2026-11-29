# Working on Verus for GPU

Rules and commands for anyone, human or agent, who changes this tree. Read `DESIGN.md`
first: it says what the product is and which rules must keep holding.

## The goal, and what is not the goal

The goal is one framework in which an inference engine's host code and its GPU kernels are
written and verified together. Before starting a piece of work, check it against that goal.
The following are not the goal and need the maintainer's explicit go-ahead: verifying
third-party kernels one by one, hardening or extending faial-subgroup, tools that sit
outside Verus, fuzzing campaigns.

## Rules

1. **Stay inside the agreed change.** Do not add neighbouring improvements. Note them in the
   hand-over instead.
2. **Decisions about direction, user-visible syntax, the trusted model (`gpu/lib/gpu.rs`,
   the participation pass) and the meaning of a conformance verdict belong to the
   maintainer.** Propose them in an RFC under `gpu/rfcs/`; do not settle them in code.
3. **Never weaken, delete or rewrite a test to make it pass.** A case whose expected result is
   wrong is fixed by re-running the reference (rule 4) and recording why it changed.
4. **Reproduce against the reference.** Expected results of `gpu/tests/kernels` come from
   running the pinned faial-subgroup (`gpu/tests/kernels/ORACLE`), not from reading its source
   and not from what the port produces. When the port and the reference disagree, classify the
   disagreement in `gpu/tests/kernels/DISAGREEMENTS.md`.
5. **Unsupported means rejected.** A construct the kernel syntax does not handle must produce
   an error naming the capability. Do not approximate the program.
6. **Nothing generated is trusted.** Do not add `assume`, `admit`, `external_body`,
   `#[verus::trusted]` or a new axiom to an expansion or to a kernel, and do not relax the
   kernel profile. A change to the trusted files needs the maintainer's review.
7. **Report only what ran.** State the commands that were run and their results. A check that
   was skipped or could not run is reported as skipped. Passing checks are necessary, not
   sufficient: say what they do not cover.
8. **Commit locally, never push.** Small commits on the `gpu` branch, one concern each. Pushing,
   opening pull requests and changing faial-subgroup are the maintainer's to ask for.
9. **Bounded back-and-forth.** If a check still fails after three attempts at the same
   problem, stop and report what was tried.

## Commands

These are the same commands the checks in `gpu/ci/` run.

```
# build (after a change under source/)
cd source && source ../tools/activate && vargo build --release

# fast tier: unit tests of the kernel expansion, kernel-syntax cases
gpu/ci/fast.sh

# full tier: fast tier + the 121 hand-encoded kernels + the participation tests
#            + conformance against the pinned faial-subgroup
gpu/ci/full.sh

# one kernel-syntax case, one hand-encoded item (ID, expected verdict, file)
python3 gpu/tools/check.py KS1 verifies gpu/tests/kernels/barrier/cav21.rs
python3 gpu/tools/check.py B1 verifies gpu/tests/model/bench/b1_drf_saxpy.rs

# what a kernel expands to
source/target-verus/release/gpu-kernel expand FILE.rs      # built by: cargo build --release -p verus_gpu_kernel
```

## Where things are

| Path | What |
|---|---|
| `gpu/DESIGN.md` | boundaries, trusted base, rules |
| `gpu/rfcs/` | decisions with their reasons; a decided RFC is not edited, it is superseded |
| `gpu/lib/gpu.rs` | the trusted model |
| `source/gpu_kernel/` | kernel syntax: expansion and inference (untrusted) |
| `gpu/tests/model/` | kernels written by hand against the model (regression for the model and the pass) |
| `gpu/tests/kernels/` | kernels in the kernel syntax, by capability, with reference verdicts |
| `gpu/tools/` | harness and checkers |

## Hand-over

End a piece of work with: what changed, the commands run and their results, what was not
checked, anything noticed but left alone, and open questions for the maintainer.
