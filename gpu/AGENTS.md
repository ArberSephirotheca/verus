# Working on Verus for GPU

GPU kernels and the host code that launches them, written and verified together in Verus:
the tree under `gpu/`, and the kernel syntax in `source/gpu_kernel`.

- `gpu/x` lists the commands. `gpu/x lint` and `gpu/x fast` must pass before a change is
  handed over; `gpu/x changed` runs the steps your change calls for. A failing check says
  what to do.
- The trusted files (`gpu/trusted.lock`), user-visible syntax and the direction of the work
  are the maintainer's to decide: propose them, do not settle them in code.
- Commit locally. Pushing is the maintainer's to ask for.
- Report the commands you ran and what they printed, and say what was not checked.
<!-- domain -->
- `gpu/DESIGN.md` says what the pieces are and which rules must keep holding; `gpu/rfcs/` has
  the decisions with their reasons.
<!-- /domain -->
<!-- process -->

## Working rules

1. Stay inside the agreed change. Note neighbouring improvements in the hand-over instead of
   making them.
2. Not the goal, and in need of the maintainer's explicit go-ahead: verifying third-party
   kernels one by one, hardening or extending faial-subgroup, tools that sit outside Verus,
   fuzzing campaigns. The goal is one framework in which an inference engine's host code and
   its kernels are verified together; check a piece of work against it before starting.
3. When the port and the reference disagree on a case, classify the disagreement in
   `gpu/tests/kernels/DISAGREEMENTS.md` (our bug, its bug, an intended difference with its
   reason). After `gpu/x record`, read the twin: it must say what the kernel says.
4. If a check still fails after three attempts at the same problem, stop and report what was
   tried.
5. End a piece of work with: what changed, the commands run and their results, what was not
   checked, anything noticed but left alone, and open questions for the maintainer.
6. `gpu/notes/` has the fact sheets of the feasibility study (the two papers, faial-subgroup,
   Verus's internals, other verifiers). Background, not maintained.
<!-- /process -->
