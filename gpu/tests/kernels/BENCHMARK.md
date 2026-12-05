# The paper's benchmark in the kernel syntax

The WarpDRF benchmark exists in this tree as kernels written by hand against the model
(`gpu/tests/model`: every item with its footprints, schedules, invariants and proofs). This
table says, item by item, what the kernel syntax makes of the same kernel: the kernel author
writes the CUDA-style body and a launch contract, everything else is inferred.

*Port* is what Verus says about the case; *Reference* is what faial-subgroup says about its
CUDA twin (`conform.py`, which also says what the classes are). Those two columns and the count below
the table are written by `conform.py benchmark` from the two results; the rest is written by
hand.

| Item | Kernel | Case | Port | Reference | |
|---|---|---|---|---|---|
| B1 | `drf-saxpy.cu`, on a grid | `grid/saxpy.rs` | drf | drf |  |
| B2 | `racy-saxpy.cu` | `block/racy_saxpy.rs` | racy | racy | written on one block |
| B3 | `drf-cav21.cu`: barriers in a loop | `barrier/cav21.rs` | drf | drf |  |
| B3r | `racy-cav21.cu`: one barrier removed | `barrier/racy_cav21.rs` | racy | racy |  |
| B4 | repeated `__syncwarp` | `warp/repeated_syncwarp.rs` | drf | drf |  |
| B5 | a shuffle does not order memory | `warp/racy_shuffle.rs` | racy | racy |  |
| B6 | shuffle then `__syncwarp` | `warp/shuffle_syncwarp.rs` | drf | drf |  |
| B6x | B6 with two warps in the block | `warp/shuffle_syncwarp_two_warps.rs` | racy | racy |  |
| B7 | `__syncwarp` under `tid < 16` | `warp/tid_guarded_syncwarp.rs` | nonuniform | nonuniform |  |
| B7u | a guard that mentions the thread index and is the same in every lane of a warp (aligned early exit) | `warp/aligned_guard.rs` | nonuniform | nonuniform | both tools reject it; the hand-encoded item verifies, with the schedule stated through the first lane of the warp |
| B7n | the same guard without the alignment facts | (none) | | | not written separately: the port rejects the guard with or without the facts |
| B8 | block barriers and a reduction in a loop | `warp/repeated_barrier.rs` | drf | drf |  |
| B8r | the racy variant | `warp/racy_repeated_barrier_sites.rs` | racy | racy |  |
| B9 | paper Figure 1 (llama.cpp `mm_ids_helper`) | `warp/fig1_mm_ids.rs` | racy | racy |  |
| B9f | Figure 1 with the merged fix | `warp/fig1_fixed.rs` | drf | drf |  |
| B9p | paper Figure 5: a reduction in loops whose bounds depend on the lane | `warp/fig5_lane_loops.rs` | nonuniform | drf | **the reference reports `drf`**; see DISAGREEMENTS, KW11 |
| S1 | 32-lane butterfly reduction by xor-shuffles | `warp/shuffle_reduction.rs` | drf | drf | as a loop; safety only. The hand-encoded item also proves that every lane ends with the sum, which needs a postcondition and operand invariants the syntax does not have |
| S1n | its two functional negatives | (none) | | | functional: no counterpart |
| S2 | strided ownership, symbolic block size | `stride/strided_ownership.rs` | drf | drf |  |
| S3 | ping-pong between two buffers across a barrier loop | `barrier/pingpong.rs` | drf | drf |  |
| S3-racy | the same with one buffer | `barrier/racy_single_buffer.rs` | racy | racy |  |
| S4 | paper Figure 4: a warp barrier under a guard loaded from memory | `warp/fig4_memory_guard.rs` | drf | nonuniform | the port accepts it since 2026-11-29 (the guard is the value of the cell in the warp phase, `Run::stable`); the reference rejects it (`DISAGREEMENTS.md`, KW17) |
| X1 | barrier under a thread-dependent condition | `barrier/tid_guarded_barrier.rs` | nonuniform | nonuniform |  |
| X2 | barrier loop with a thread-dependent bound | `barrier/loop_tid_bound.rs` | nonuniform | nonuniform |  |
| X3 | barrier loop with a uniform bound | `barrier/loop_uniform.rs` | drf | no-accesses |  |
| X4 | `drf-warp.cu` (documented, not checked, in the reference's own tests) | `faial/syncwarp_tree.rs` | drf | drf |  |
| X5 | `racy-warp.cu` (likewise) | `warp/racy_syncwarp_tree.rs` | racy | racy |  |
| X6 | read congruence: an index made of a loaded value | `faial/read_congruence.rs` | drf | drf | the kernel never stores to the array, so every thread that loads a cell of it gets the same value, and the inference names it |
| X7 | a warp barrier in a block of several warps | `warp/per_warp_broadcast.rs` | drf | drf |  |
| X8 | the loop body of B8 moved into a helper function | (none) | | | not expressible: a kernel cannot call a function that accesses memory or synchronises |
| X9 | rows of a symbolic stride | `block/row_ownership.rs` | drf | drf | the hand-encoded item needs non-linear hints for the race proof; here it is generated |
| X10 | an index made of the result of a full-warp reduction | `warp/reduce_result_index.rs` | racy | racy | both tools report a race (the paper counts this as a false positive of the checker); the hand-encoded item verifies |
| X11 | a loop whose exit depends on a reduction result | (none) | | | not expressible: a loop around a collective must have bounds known to the inference |
| G1 | a warp barrier duplicated into both arms of a lane-dependent branch | `warp/dup_site_syncwarp.rs` | nonuniform | nonuniform |  |
| G2 | iteration skew | `warp/fig5_lane_loops.rs` | nonuniform | drf | the same defect as B9p |
| G3 | a block barrier in both arms of a thread-dependent branch | `barrier/convergent_if.rs` | nonuniform | nonuniform |  |

32 of the 36 items have a case in the kernel syntax; on 29 of them the port and the reference are in the same class.

Not in the table: the items of `gpu/tests/model` about the trusted pieces themselves (attacks
on the thread handle and on the kernel profile, the regression items of the audit), tensor
cores and clusters, which the kernel syntax does not have yet.
