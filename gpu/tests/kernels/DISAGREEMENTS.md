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

| Case | What | Reference | Port | Class | Confirmed |
|---|---|---|---|---|---|
| KG2 | `grid/racy_no_block_offset.rs`: every block stores the literal `1` to `y[threadIdx.x]` | `drf`: two stores of the same literal are taken not to conflict (the `payload` of a write in its protocol) | `racy`: two blocks store to the same cell and nothing orders them | **intended**. The model (`gpu/lib/gpu.rs`) follows Condition 1 as written: any two stores to one cell in one phase conflict, whatever they store. The maintainer decided on 2026-11-29 that the model keeps this strict definition. With a stored value that is not a literal the reference reports the race too (checked: `y[threadIdx.x] = threadIdx.x + blockIdx.x` is `racy` under `--all-dims --all-levels`). | 2026-11-29 |
| KF2 | `faial/loop1.rs` (after the reference's `drf-loop1.cu`): every thread stores the literal `0` to `y[0]` | `drf`, for the same reason as KG2. Its examples `drf-loop3`, `4`, `5` (commented there "benign data-race") and `6` have the same store | `racy`, in one block and between blocks | **intended**, as KG2 | 2026-11-29 |
| KF12 | `faial/read_congruence.rs` (after `drf-read-congruence.cu`, `--block-dim=32`): `base = A[t / 32]; out[base + t] = t` | `drf`: two threads that load the same cell get the same value, so their indices differ by the thread index | `racy`: an index made of a loaded value is any cell | **port**: a limitation of the inference. The model can say this (a cell nobody stores to has one value per warp and phase, `Run::stable`; the hand-encoded `tests/model/extra/x6_read_congruence.rs` uses it), the kernel syntax does not yet. Across warps the model itself does not relate the values; the maintainer decided on 2026-11-29 that it shall (`rfcs/0003`, Open 2) | 2026-11-29 |
| KW11 | `warp/fig5_lane_loops.rs` (WarpDRF paper, Figure 5): a reduction inside loops whose bound is `tid < 16 ? 2 : 4` | `drf`, with `subgroup_uniformity: drf` (`--subgroup-size=32 --block-dim=32`) | `nonuniform`: the loop bounds depend on the thread index, so lanes 0..15 leave the loops while lanes 16..31 still execute the reduction | **reference**: a missed participation violation, as far as the twin shows. It reports the violation when the bound is `threadIdx.x` itself, and when the same lane-dependent value guards a branch (`if (bound > 2)`); it does not when the value bounds a loop, whether it comes from `?:`, from a local, or from an assignment under `if (tid < 16)`. Seven spellings were tried by hand; the case's twin is one of them | 2026-11-29 |
| KS8 | `barrier/data_guarded_barrier.rs`: `__syncthreads()` under `if (flag[0] > 0)` | `drf`, and `faial-sync` finds no divergence: every thread loads the same cell, so every thread takes the branch the same way | `nonuniform`: the guard of a barrier must be the same in every thread of the block, and a value loaded from memory is not known to the inference | **port**: the same limitation as KF12. The model can say that a cell nobody stores to has one value for a warp and phase (`Run::stable`; `tests/model/stretch/s4_fig4_memory_guard.rs` does it for a warp barrier); the kernel syntax does not use it yet, and for a block barrier the model itself has no value that is the same for the whole block (to be added, as for KF12) | 2026-11-29 |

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
4. From the report of the tool-building agent, each reproduced with the reference's binary:
   a halving loop that does not start at a power of two (`for (s = 6; s > 0; s >>= 1)`) is
   analysed as "powers of two in range" (one missed race and one false alarm constructed);
   an unsigned wrap-around in a guard (`threadIdx.x - 1 < 1`) is not modelled in the default
   logic (one false alarm, and one missed race that `--logic QF_AUFBV` also misses); with the
   solver time limit `-t` the verdict of `drf-cav21.cu` was not reproducible across two runs.
   The files are in the session's scratch directory and are not part of this tree.
