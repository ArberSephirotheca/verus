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

These are the commands the checks in `gpu/ci/` run.

```
# build (after any change under source/: the kernel syntax is part of `verus!`)
cd source && source ../tools/activate && vargo build --release

# fast tier (about 4 minutes, no OCaml): unit tests of the expansion, every kernel-syntax
# case, conformance against the recorded reference, the tampering check, the example
gpu/ci/fast.sh

# full tier: fast tier + the reference run again + the hand-encoded kernels
#            + the participation tests and audit reproductions
gpu/ci/full.sh

# is the branch still fine on today's upstream Verus? (scratch worktree; the branch is not touched)
gpu/ci/latest-verus.sh

# one case (ID, expected verdict, file), in the kernel syntax or hand-encoded
python3 gpu/tools/check.py KS1 verifies gpu/tests/kernels/barrier/cav21.rs
python3 gpu/tools/check.py B1 verifies gpu/tests/model/bench/b1_drf_saxpy.rs

# what a kernel expands to; its CUDA twin; its inferred protocol
source/target-verus/release/gpu-kernel expand FILE.rs        # built by: cargo build --release -p verus_gpu_kernel
source/target-verus/release/gpu-kernel emit-cuda FILE.rs
source/target-verus/release/gpu-kernel emit-protocol FILE.rs

# the reference: record what it says about new or changed cases; compare without it
python3 gpu/tools/conform.py record [ID ...]     # needs faial-subgroup and its toolchain
python3 gpu/tools/conform.py check  [ID ...]
python3 gpu/tools/conform.py benchmark           # the result columns of tests/kernels/BENCHMARK.md
```

Where the reference is: a checkout of faial-subgroup at the commit the records name, built
(`dune build`). The tools look in `$FAIAL_SUBGROUP`, then in the line `FAIAL_SUBGROUP=DIR` of
`gpu/local.env`, then in `faial-subgroup` next to this repository. `gpu/local.env` and
`gpu/notes-local/` (working notes that are not published) belong to one machine and are not
tracked.

## Adding a case

1. Write the kernel under `gpu/tests/kernels/<capability>/`, add it to `items.txt`.
2. `conform.py record ID`: the twin and the reference's verdict and events are written next
   to it. Read the twin: it must say what the kernel says.
3. Mark where Verus must report what (`//~ ERROR[tag]`) from what the checker reports, and
   run `check.py`.
4. `conform.py check ID`. A disagreement is not fixed by editing the case: classify it in
   `DISAGREEMENTS.md`.

## Where things are

| Path | What |
|---|---|
| `gpu/DESIGN.md` | boundaries, trusted base, rules |
| `gpu/rfcs/` | decisions with their reasons; a decided RFC is not edited, it is superseded |
| `gpu/proto/` | prototypes of proposals to the model, each a copy of `gpu/lib/gpu.rs` with the proposal and the items that check it (`tensor_values/`: RFC 0008). Not part of the model, not run by the tiers |
| `gpu/lib/gpu.rs` | the trusted model |
| `source/gpu_kernel/` | kernel syntax: expansion and inference (untrusted) |
| `gpu/tests/model/` | kernels written by hand against the model (regression for the model and the pass) |
| `gpu/tests/kernels/` | kernels in the kernel syntax, by capability, each with its CUDA twin and the reference's record; `CAPABILITIES.md`, `DISAGREEMENTS.md`, `BENCHMARK.md` |
| `gpu/tools/` | `harness.py`, `check.py` (Verus on one case), `oracle.py` (the reference on a twin), `events.py` (protocols executed on a launch), `conform.py` (the comparison), `tamper.py` (wrong expansions must be rejected) |
| `gpu/examples/` | host code and kernels together |
| `gpu/ci/` | the tiers |
| `gpu/notes/` | working notes of the feasibility study (2026-11-28): the two papers, faial-subgroup, Verus's internals, other verifiers, the compiler-side plan. Background, not maintained; see its `README.md` |

## Hand-over

End a piece of work with: what changed, the commands run and their results, what was not
checked, anything noticed but left alone, and open questions for the maintainer.
