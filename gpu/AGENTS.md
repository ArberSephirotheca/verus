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
