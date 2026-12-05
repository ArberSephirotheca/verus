# Kernels written by hand against the model

Each item is a kernel (or an attack on the model) written per thread against `gpu/lib/gpu.rs`,
with the contract that the kernel syntax would otherwise infer. The suite is the regression
for the trusted model and for the participation pass: what must verify, what must not, and
which obligation Verus has to blame.

    gpu/x model                 every item of items.txt
    gpu/x check B3              one item, with the reasons

`items.txt` says per group what it shows. How a rejected item marks the place and the
obligation to be blamed (`//~ ERROR[tag]`) is in the header of `gpu/tools/check.py`; the tags
are the `OBL[...]` comments of `gpu/lib/gpu.rs`. A new kernel starts from
`template/kernel_template.rs`, which is commented step by step and is itself an item.

## What is enforced where

"Kernel code" is everything in the kernel file (and the files it loads).

| What must hold | Enforced by | Mechanism | Items that test it |
|---|---|---|---|
| Condition 1 inside a block: conflicting accesses are ordered | Verus + `gpu.rs` | `Protocol::race_free` (two threads), conformance of every access to the footprint | B2, B3r, B5, B6x, B8r, B9, the `-lie` items |
| Condition 1 between blocks | Verus + `gpu.rs` | without clusters `GridProtocol::grid_free`, in clusters `ClusterProtocol::cluster_free`; `State::quiescent` asks about every block for global cells | A05, A05b, A08, GR1n-a, GR1n-b, B9f-g8; K3n, K4n, K7n, K7g-n |
| Condition 2, semantic half: every lane performs the same event sequence with the same guard values | Verus + `gpu.rs` | cluster / block / warp schedules without a block / thread / lane parameter | B7, B7n, B9p, S4n, X1, X2, X11n, K6n |
| Condition 2, structural half: the k-th event is the same dynamic instance | Verus, participation pass (rules R1, R2) | divergence of control over the SST of each body, for the cluster, the block and the warp | G1, G2, G3, B7-raw, M1n, T8n, K6n-raw |
| A loaded value is the same for a group of threads only if nobody may write the location while the group could load it | Verus + `gpu.rs` | `Buf::read` gives the value a name per interval: `run.stable` for a warp phase (`quiescent`), `run.block_stable` for a block phase (`block_quiescent`), `run.grid().stable` for the launch and a global cell (`grid_quiescent`); each condition ranges over the write footprints of every block | S4, S4n, A08, GR2, GR3, X6; V1, V2, V3n, V4, V5n, V6n, V7n |
| Distributed shared memory is accessed only while it exists | Verus + `gpu.rs` | a remote load lies between two cluster barriers: cluster phase at least 1, and `csyncs` barriers promised and checked at the end of the body | K3n, K5n, K5n-lie |
| The pass sees every event | Verus, participation pass (rule R0) | roles travel with functions; no closure, function value or `dyn` may perform an event | A03, A03b, A03c, A04, A03r, A04r |
| Every lane reaches every primitive: kernel code terminates | Verus (decreases; callee whitelist via `opens_invariants none`; with the patch, `--no-cheating` rejects the termination opt-outs in untrusted code) and the pass (no opt-out in code a convergent function can reach) | | A16; A02, A02b, A02c, RT13 |
| All kernel code is checked | Verus (`--no-external-by-default`; with the patch, `--no-cheating` rejects `#[verifier::external]` trait implementations in untrusted code) and the pass (every implementation that kernel code can reach must be checked code) | | N02, N03; N01, N03x, P1, P4, RT12 |
| Kernel code cannot assume anything | Verus (`--no-cheating` below `#[verus::untrusted]`; the roles `primitive` and `uniform` are trusted-only), rustc (`#[forbid(unsafe_code)]`) | the checker owns the crate root | A01, A15, RT8, RT9, RT10, RT2, A06b |
| Kernel code is device code: no launch, no allocation, no lock, nothing that blocks | Verus + `gpu.rs` | `Kernel::body` is `opens_invariants none`; no host-side function is | A07, P2, P3 |
| The kernel object is shared between threads soundly | rustc + `gpu.rs` | `K: Sync` on the launch rules | A06, A06b |
| No two launches overlap | rustc + Verus + `gpu.rs` | the launch borrows the `Device` exclusively and may touch only its buffers | A07, A07b |
| Thread handles cannot be forged, copied or edited | rustc + Verus | opaque `Thread`, created only by the launch rules | RT1 to RT5 |

## Proof patterns that were needed

| Situation | What to write | Example |
|---|---|---|
| loop with events | invariant `th@ == (State { .., ..old(th)@ })`, schedule as `Seq::new` | `bench/b3_drf_cav21.rs` |
| guard uniform through launch facts | hint that `blockDim.x * blockIdx.x` is a multiple of 32 | `bench/b7u_aligned_guard.rs` |
| grid launch, cells indexed by `blockIdx*blockDim + threadIdx` | `lemma_block_offset` in `grid_free` | `bench/b1_drf_saxpy.rs` |
| grid launch with a `__shared__` array | `self.s.shared()` in `pre`, `dev.alloc_shared` in the host | `grid/gr1_shared_scratch_grid.rs` |
| `i += blockDim` loops | `lemma_small_mod`, `lemma_mod_add_multiples_vanish` | `stretch/s2_strided_ownership.rs` |
| product of two symbolic values in an index | a nonlinear lemma `a < b ==> a*s + s <= b*s` | `extra/x9_row_ownership_symbolic_stride.rs` |
| guard that depends on memory | the cell must be quiescent: nobody of the block writes it concurrently, and if it is global nobody of another block writes it at all (`l.gdim == 1`, or a `__shared__` cell, or a read-only cell); schedule uses `l.run.stable(..)` | `stretch/s4_fig4_memory_guard.rs`, `grid/gr2_fig4_shared_cell_grid.rs`, `grid/gr3_global_readonly_guard_grid.rs` |
| index that depends on a loaded value / a reduction | footprint uses `l.run.stable(..)` / `reduce_result(..)` | `extra/x6_read_congruence.rs`, `extra/x10_reduce_result_index.rs` |
| what the other lanes send to a collective | `operand_inv` | `stretch/s1_butterfly_reduction.rs` |
| data-dependent trip count | schedule defined from `reduce_result` | `extra/x11_reduction_controlled_loop.rs` |
| helper function called by the body | `opens_invariants none` on the helper, and `#[verifier::block(convergent)]` if it performs events | `extra/x8_helper_function.rs` |
| blocks of a cluster exchanging data | writes before a cluster barrier, loads after it, a second barrier at the end; footprints in terms of `cp` | `cluster/k1_cluster_gather.rs`, `cluster/k12_rounds.rs` |
| what a kernel computes, on one block and on a grid | the promise `next` per block phase, `left_phase` before a load, the host through `launch_v` / `launch_grid_v` | `phase_memory/p1_staged.rs`, `grid_memory/gp1_rotate_on_a_grid.rs` |
| what a round-based kernel computes | the rounds as lemmas without threads, an induction for what they add up to | `phase_memory/p2_reduction.rs`, `grid_memory/gp4_rounds_per_block.rs` |
| a tensor-core product with its value | `mma_inv` says which element a lane holds in which register; lemmas without threads from the layout | `tensor_values/tp2_mma_tile.rs` |

## Limits

* A `for` loop cannot contain an event: its exit depends on an iterator, which the pass does
  not treat as uniform. Use `while th.uniform_cluster(c)` / `while th.uniform_block(c)` /
  `while th.uniform_warp(c)`. A guard result must be used directly as a condition, or bound
  with `let` and an initializer.
* Device code may call only what vstd declares `opens_invariants none`: `wrapping_*`,
  `count_ones`, casts and operators are fine; `core::cmp::min`, `max`, `checked_add`,
  `saturating_add` are rejected and must be written inline.
* One-dimensional blocks and grids, warp width 32. No votes, one form of `mma.sync`, buffers
  of u32 cells (a float is kept as its bits, a 16-bit element in the lower half of a cell).
* Clusters: loads through distributed shared memory only, no stores; nothing is said about
  the value of a remote load or about values across a cluster barrier; a guard around a
  cluster barrier cannot depend on memory.
* Values are not derived across a warp barrier.
* No atomics, on purpose: they wait for a theory.
* Not policed: `#[verus::internal(..)]` attributes written by hand; `#[cfg(..)]` (Verus
  verifies the configuration it is run with); `--no-verify` skips the pass together with
  verification.
* The argument for the participation pass and for the cluster level is on paper
  (`gpu/docs/participation/README.md`); the mechanised theorem of the WarpDRF paper covers
  one warp.
