# Where the port and the reference disagree

One row per case on which `gpu/tools/conform.py check` finds the port (Verus with the kernel
syntax) and the reference (faial-subgroup at the commit in each case's `.expect.json`: its
`faial-drf` for memory and warp participation, its `faial-sync` for barrier divergence) in
different verdict classes, or their protocols giving different events. The case stays as it
is; the row says what each side reports and how the difference is classified:

- **port**: a bug in the port, to be fixed;
- **reference**: a bug or a limitation of the reference;
- **intended**: the two are meant to differ, for the stated reason.

A classification is a proposal until the maintainer has confirmed it (column *Confirmed*).
Only the maintainer closes a row as *intended*.

Two rows were closed on 2026-11-29 by making the port and the model agree with the reference:
KF12 (`faial/read_congruence.rs`) and KS8 (`barrier/data_guarded_barrier.rs`), both about
values loaded from memory. The model now relates the values that threads of different warps
and blocks load from one cell, and the port uses it (`gpu/DESIGN.md`, "What the model says
about values").

| Case | What | Reference | Port | Class | Confirmed |
|---|---|---|---|---|---|
| KG2 | `grid/racy_no_block_offset.rs`: every block stores the literal `1` to `y[threadIdx.x]` | `drf`: two stores of the same literal are taken not to conflict (the `payload` of a write in its protocol) | `racy`: two blocks store to the same cell and nothing orders them | **intended**. The model (`gpu/lib/gpu.rs`) follows Condition 1 as written: any two stores to one cell in one phase conflict, whatever they store. The maintainer decided on 2026-11-29 that the model keeps this strict definition. With a stored value that is not a literal the reference reports the race too (checked: `y[threadIdx.x] = threadIdx.x + blockIdx.x` is `racy` under `--all-dims --all-levels`). | 2026-11-29 |
| KF2 | `faial/loop1.rs` (after the reference's `drf-loop1.cu`): every thread stores the literal `0` to `y[0]` | `drf`, for the same reason as KG2. Its examples `drf-loop3`, `4`, `5` (commented there "benign data-race") and `6` have the same store | `racy`, in one block and between blocks | **intended**, as KG2 | 2026-11-29 |
| KW11 | `warp/fig5_lane_loops.rs` (WarpDRF paper, Figure 5): a reduction inside loops whose bound is `tid < 16 ? 2 : 4` | `drf`, with `subgroup_uniformity: drf` (`--subgroup-size=32 --block-dim=32`) | `nonuniform`: the loop bounds depend on the thread index, so lanes 0..15 leave the loops while lanes 16..31 still execute the reduction | **reference**: a missed participation violation, as far as the twin shows. It reports the violation when the bound is `threadIdx.x` itself, and when the same lane-dependent value guards a branch (`if (bound > 2)`); it does not when the value bounds a loop, whether it comes from `?:`, from a local, or from an assignment under `if (tid < 16)`. Seven spellings were tried by hand; the case's twin is one of them | 2026-11-29 |
| KL3 | `loads/mode_guards_shuffle.rs`: a shuffle under `if (mode[threadIdx.x / 32] == 1)`, where the kernel never stores to `mode` | `nonuniform` (`subgroup_uniformity: undefined_behavior`, `--subgroup-size=32 --block-dim=64`); the same with `mode[0]` and with one warp | `drf`: every lane of a warp loads the same cell, nobody stores to it, so the lanes take the branch the same way | **reference**: a limitation. In its warp analysis the result of a load is a local variable of the thread about which nothing is recorded (`inference/lib/subgroup_source.ml`, `ReadAccessStmt`), so the participation check cannot show that two lanes decide the branch alike: such a variable is not in the uniform set (`drf/lib/subgroup_uniformity.ml`), and each of the two symbolic threads of the solver query gets its own copy of it (`subgroup_uniformity_solver.ml`, `Memory.project_bexp`). Its analysis without `--subgroup-size`, and `faial-sync`, model a load as a function of the array, the number of preceding stores and the index, which two threads share; that is why a block barrier under the same kind of guard is accepted (`barrier/data_guarded_barrier.rs`, which agrees). The same limitation makes it reject the paper's Figure 4 (`warp/fig4_memory_guard.rs`, where the port rejects too, for a reason of its own: see KL6) | no |
| KL6 | `loads/stored_flag_barrier.rs`: `__syncthreads()` under `if (flag[0] > 0)`, and two barriers later thread 0 stores to `flag[1]` | `drf`, no divergence: a load is tied to the number of stores to the array that precede it in the program text, so the loads of `flag[0]` agree | `nonuniform`: the kernel stores to `flag` somewhere, so a value loaded from it is not known to the inference, and an unknown guard around a barrier is an error | **port**: a limitation of the inference. It names a loaded value only for a buffer the kernel never stores to (the launch-wide value of the model). The model can also name the value a cell has during one block phase or one warp phase (`run.block_stable`, `run.stable`); the syntax does not use those yet. With them the port would accept this case and the paper's Figure 4 | no |

## Observations about the reference that are not disagreements of a case

Found while building the comparison; they affect how its verdicts are read. Nothing in
faial-subgroup was changed.

1. **Launch shape.** Without `--all-dims` the reference fixes `blockDim` (default 1024) and
   `gridDim`, and without `--all-levels` it checks one block only. The suite therefore runs it
   with `--all-dims --all-levels`: every launch shape the twin's `__assume`s allow, threads of
   one block and blocks of one grid.
2. **Subgroup route and `--all-dims`.** With `--subgroup-size=32 --all-dims` the memory
   obligations do not carry the kernel's `__assume(blockDim.y == 1 && blockDim.z == 1)`, and
   `warp/repeated_barrier` is reported racy with two threads that differ only in
   `threadIdx.y`. With `--block-dim=32`, as in the reference's own tests, it is `drf`. The
   warp cases are therefore recorded with `--subgroup-size=32 --block-dim=32`.
3. **Kernels without memory accesses** are reported by `faial-drf` as "nothing to check"
   (exit status 1 in text mode), also when they contain barriers. Participation at the block
   barrier is the business of the separate tool `faial-sync`; the suite runs both.
   On `faial/delin_gridstride` (after the reference's `drf-delin-gridstride.cu`: a barrier
   in a loop `for (i = idx; i < rounded; i += stride)` whose start depends on the thread and
   whose number of iterations does not) `faial-sync` reports a divergence on the twin. The
   port rejects that loop by name, so there is no verdict of ours to compare.
4. **A value loaded from a `__shared__` array is taken as the same in two blocks.** Every
   block has its own instance of a shared array. On

   ```c
   __global__ void k(unsigned int *out) {
     __shared__ unsigned int s[1];
     unsigned int base = s[0];
     if (base < 1000) out[base + blockIdx.x * blockDim.x + threadIdx.x] = threadIdx.x;
   }
   ```

   the reference reports `drf` under `--all-dims --all-levels`, although two blocks whose
   `s[0]` differ by a multiple of `blockDim.x` store to the same cells of `out`. (The kernel
   loads memory it never initialised. When `s[0]` is stored first and loaded after a
   barrier, the reference reports the race.) The model refuses the corresponding encoding
   (`gpu/tests/model/values/v5n_shared_has_no_launch_value.rs`), and the port does not name
   values loaded from shared arrays at all.
5. From the report of the tool-building agent, each reproduced with the reference's binary:
   a halving loop that does not start at a power of two (`for (s = 6; s > 0; s >>= 1)`) is
   analysed as "powers of two in range" (one missed race and one false alarm constructed);
   an unsigned wrap-around in a guard (`threadIdx.x - 1 < 1`) is not modelled in the default
   logic (one false alarm, and one missed race that `--logic QF_AUFBV` also misses); with the
   solver time limit `-t` the verdict of `drf-cav21.cu` was not reproducible across two runs.
   The files are in the session's scratch directory and are not part of this tree.
