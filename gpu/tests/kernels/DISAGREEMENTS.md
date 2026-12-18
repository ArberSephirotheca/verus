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

Three rows were closed on 2026-11-29, all about values loaded from memory. KF12
(`faial/read_congruence.rs`) and KS8 (`barrier/data_guarded_barrier.rs`) by making the port
and the model agree with the reference: the model now relates the values that threads of
different warps and blocks load from one cell, and the port uses it. KL6 (`loads/stored_flag_barrier.rs`: a barrier under
`if (flag[0] > 0)` in a kernel that stores to `flag[1]` two barriers later) by a change of the
port alone: where a barrier or a collective depends on a value loaded from a buffer the
kernel stores to, the inference now names it as the value the cell has in that block phase or
warp phase, and Verus proves at the load that no store falls on the cell there. That change
also made the port accept the paper's Figure 4, which is the row KW17, and showed the limit
that is the row KL13.

| Case | What | Reference | Port | Class | Confirmed |
|---|---|---|---|---|---|
| KG2 | `grid/racy_no_block_offset.rs`: every block stores the literal `1` to `y[threadIdx.x]` | `drf`: two stores of the same literal are taken not to conflict (the `payload` of a write in its protocol) | `racy`: two blocks store to the same cell and nothing orders them | **intended**. The model (`gpu/lib/gpu.rs`) follows Condition 1 as written: any two stores to one cell in one phase conflict, whatever they store. The maintainer decided on 2026-11-29 that the model keeps this strict definition. With a stored value that is not a literal the reference reports the race too (checked: `y[threadIdx.x] = threadIdx.x + blockIdx.x` is `racy` under `--all-dims --all-levels`). | 2026-11-29 |
| KF2 | `faial/loop1.rs` (after the reference's `drf-loop1.cu`): every thread stores the literal `0` to `y[0]` | `drf`, for the same reason as KG2. Its examples `drf-loop3`, `4`, `5` (commented there "benign data-race") and `6` have the same store | `racy`, in one block and between blocks | **intended**, as KG2 | 2026-11-29 |
| KW11 | `warp/fig5_lane_loops.rs` (WarpDRF paper, Figure 5): a reduction inside loops whose bound is `tid < 16 ? 2 : 4` | `drf`, with `subgroup_uniformity: drf` (`--subgroup-size=32 --block-dim=32`) | `nonuniform`: the loop bounds depend on the thread index, so lanes 0..15 leave the loops while lanes 16..31 still execute the reduction | **reference**: a missed participation violation, as far as the twin shows. It reports the violation when the bound is `threadIdx.x` itself, and when the same lane-dependent value guards a branch (`if (bound > 2)`); it does not when the value bounds a loop, whether it comes from `?:`, from a local, or from an assignment under `if (tid < 16)`. Seven spellings were tried by hand; the case's twin is one of them | 2026-11-29 |
| KL3 | `loads/mode_guards_shuffle.rs`: a shuffle under `if (mode[threadIdx.x / 32] == 1)`, where the kernel never stores to `mode` | `nonuniform` (`subgroup_uniformity: undefined_behavior`, `--subgroup-size=32 --block-dim=64`); the same with `mode[0]` and with one warp | `drf`: every lane of a warp loads the same cell, nobody stores to it, so the lanes take the branch the same way | **reference**: a limitation. In its warp analysis the result of a load is a local variable of the thread about which nothing is recorded (`faial-subgroup:inference/lib/subgroup_source.ml`, `ReadAccessStmt`), so the participation check cannot show that two lanes decide the branch alike: such a variable is not in the uniform set (`faial-subgroup:drf/lib/subgroup_uniformity.ml`), and each of the two symbolic threads of the solver query gets its own copy of it (`subgroup_uniformity_solver.ml`, `Memory.project_bexp`). Its analysis without `--subgroup-size`, and `faial-sync`, model a load as a function of the array, the number of preceding stores and the index, which two threads share; that is why a block barrier under the same kind of guard is accepted (`barrier/data_guarded_barrier.rs`, which agrees). The same limitation makes it reject the paper's Figure 4 (KW17) | 2026-11-29 |
| KW17 | `warp/fig4_memory_guard.rs` (WarpDRF paper, Figure 4; benchmark S4): one warp loads `g[0]`, and under `if (r == 0)` executes `__syncwarp()`, after which thread 0 stores to `g[0]` | `nonuniform` (`subgroup_uniformity: undefined_behavior`, `--subgroup-size=32 --block-dim=32`) | `drf`: every lane loads `g[0]` in the first warp phase, the only store to it comes after the warp barrier, so the lanes take the branch the same way (the value is the model's `run.stable`, and Verus proves at the load that no store falls on the cell in that warp phase) | **reference**: the limitation of KL3, whose classification is confirmed: the guard is the result of a load, about which its warp analysis records nothing. Until 2026-11-29 the port rejected the case too, for a reason of its own (the former row KL6) | 2026-11-30 |
| KL13 | `loads/warp_ordered_block_guard.rs`: a block of one warp; thread 0 stores to `g[0]`, then `__syncwarp()`, then `__syncthreads()` under `if (g[0] > 0)` | `drf`, no divergence (`--subgroup-size=32 --block-dim=32`) | `nonuniform`: the block must agree on the guard, and it could not be shown that no thread stores to `g[0]` in the block phase of the loads (one does, before the warp barrier) | **port**: a limitation, not fixed. With one warp the lanes do agree: the warp barrier orders the store before every load. The model names a value for the whole block only when no thread of the block stores to the cell in the whole block phase (`block_quiescent`); here the value is the warp's (`run.stable`), which the block schedule cannot mention because it has no warp. A fix without a change of the model: in a block of at most 32 threads name the value as that of warp 0. It needs a second warp to be wrong: `warp/racy_fig4_two_warps.rs` | 2026-11-30 |
| KV14 | `values/store_under_unknown_condition.rs`: `c = 0; for (i = 0; i < n; i++) c = i; if (c > 2) y[threadIdx.x] = 1;` | `drf`, and no event in any launch: in its protocol the condition after the loop is `0 > 2`, the value `c` had before the loop | `drf`; the store is an event of every thread (the condition is a value the kernel inference does not know, so the site has no guard) | **reference**: a bug, as far as the twin shows. An assignment in a `for` or `while` loop that does not read the assigned variable (`c = i`, `c = 5`) is lost after the loop; when it reads the variable (`c = c + 1`) the variable is unknown afterwards, as it should be. With the store changed to `y[0] = threadIdx.x` (every thread stores its own index to one cell when `n >= 4`) the reference reports `drf` under `--all-dims --all-levels`, a missed race; without the loop (`c = n`) it reports the race. Nothing in faial-subgroup was changed. | not yet |
| KFP15 | `floats/gated_barrier.rs`: a barrier under `if (gain > 1.0f)`, where `gain` is a `float` parameter of the kernel | `nonuniform`: `faial-sync` reports a divergence (`--all-dims`). With `gain` an `int` or an `unsigned int` and the condition `gain > 1` it reports none | `drf`: an argument of the kernel is one value for the whole launch, so every thread of the block takes the branch the same way; the block's schedule names the condition as `flt(1.0f32, gain)` | **reference**: a limitation. Its front end makes a kernel parameter a parameter of the analysis only when its type is an integer or an enumeration (`faial-subgroup:inference/lib/d_to_imp.ml`); a `float` parameter is a variable about which nothing is known, and each of the two threads of a query has its own. Its protocol export shows the same: the parameter is a variable of kind `decl`, not `kernel-parameter` | 2026-12-10 |
| KFP18 | `floats/warp_gate.rs`: a shuffle under `if (temp[threadIdx.x / 32] > 0.0f)`, where the kernel never stores to `temp` | `nonuniform` (`subgroup_uniformity: undefined_behavior`, `--subgroup-size=32 --block-dim=64`) | `drf`: every lane of a warp loads the same cell, nobody stores to it, so the lanes take the branch the same way | **reference**: the limitation of KL3, here with a cell that holds a float | 2026-12-10 |
| KR4 | `contents/distinct_pages.rs`: block `b` stores into the page that `table[blockIdx.x]` names, and the launch contract of the kernel says that the table has no page twice | `racy`: two blocks may load the same page. The twin has the clause as a comment: nothing can tell the reference that two cells of an array hold different values | `drf`: the contract says that two entries differ, the host is asked for it at every launch of what the device holds then, and the stores of two blocks fall into two pages | **intended**: the port proves race freedom from a fact about the contents of memory, which the reference has no way to take. Without the clause the two agree (`loads/page_per_block.rs`, `racy`). The maintainer decided on 2026-12-10 (RFC 0013) that such a case is recorded here and that the reference is not changed for it | 2026-12-10 |
| KR15 | `contents/shared_page.rs`: block `b` loads from the page of `cache` that `prompt[blockIdx.x]` names and stores into the page that `own[blockIdx.x]` names, and the launch contract of the kernel says that no page is stored to by two blocks and that no page that is loaded from is stored to | `racy`: a store of one block and a load or a store of another may fall on one cell. The twin has the clauses as comments | `drf`: by the clauses the stores of two blocks fall into two pages, and no load falls into a page that is stored to | **intended**: as KR4, race freedom from facts about the contents of memory, which the reference has no way to take. Without the second clause the two agree (`contents/page_loaded_and_stored.rs`, `racy`) | as KR4 (2026-12-10) |
| KR19 | `contents/page_after_own_store.rs`: block `b` stores into the page of `cache` that `own[blockIdx.x]` names and, after a barrier, loads from that page and from the page that `prompt[blockIdx.x]` names; the launch contract of the kernel says that no page is stored to by two blocks and that no page that is loaded through `prompt` is stored to | `racy`, as for KR15: the twin has the clauses as comments | `drf`: by the clauses the stores of two blocks fall into two pages, and no load of one block falls into a page that another block stores to | **intended**: as KR4 and KR15 | as KR4 (2026-12-10) |
| KB10 | `block/early_exit_else.rs`: `unsigned i = threadIdx.x; if (i >= n) { return; } else { unsigned i = threadIdx.x + 1; z[i] = 1; } y[i] = i;` | `drf`. In its protocol the store to `y` is an event of every thread, also of one that has returned: thread 2 of a block of 3 with `n` = 2 stores to `y[2]` | `drf`; a thread with `i >= n` has no event | **reference**: a limitation. It follows an early exit in one form, `if (c) return;` with nothing else in the branch and no `else` (the case KB9, on which the two agree); any other `return` is a statement without effect in its protocol (`faial-subgroup:imp/lib/infer_stmt.ml`), so the statements after it are events of the thread that left. The extra events are stores that do not happen: they can report a race that is not there, and on this twin they change no verdict. Nothing in faial-subgroup was changed. | 2026-12-13 |
| KB11 | `block/racy_early_exit_else.rs`: `unsigned i = 0; if (threadIdx.x == 0) { return; } else { unsigned i = threadIdx.x; } output[i] = threadIdx.x;` | `racy`. The store to `output[0]` is an event of every thread, also of thread 0, which has returned | `racy`: every thread but thread 0 stores to `output[0]` | **reference**: the limitation of KB10 | 2026-12-13 |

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
   (`gpu/tests/model/values/v5n_shared_has_no_launch_value.rs`). The port names a value
   loaded from a shared array only where a barrier or a collective depends on it, and then as
   the value of the block's own instance in that phase (`loads/staged_flag_barrier.rs`).
5. From the report of the tool-building agent, each reproduced with the reference's binary:
   a halving loop that does not start at a power of two (`for (s = 6; s > 0; s >>= 1)`) is
   analysed as "powers of two in range" (one missed race and one false alarm constructed);
   an unsigned wrap-around in a guard (`threadIdx.x - 1 < 1`) is not modelled in the default
   logic (one false alarm, and one missed race that `--logic QF_AUFBV` also misses); with the
   solver time limit `-t` the verdict of `drf-cav21.cu` was not reproducible across two runs.
   The files are in the session's scratch directory and are not part of this tree.
