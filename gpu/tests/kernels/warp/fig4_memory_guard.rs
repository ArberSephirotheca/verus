// Paper benchmark S4, WarpDRF Figure 4: the guard of a warp barrier is a value loaded from
// memory, the same for every lane because nobody stores to the cell in that phase.
//   int r = g[0];
//   if (r == 0) { __syncwarp(); if (tid == 0) g[0] = 1; }
// The store to g[0] comes after the warp barrier, in the same block phase: the guard is the
// value g[0] has while the warp is in its first warp phase.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn memory_guard(g: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        1 <= g.len(),
{
    let r = g[0];
    if r == 0 {
        sync_warp();
        if thread_idx() == 0 {
            g[0] = thread_idx() + 1;
        }
    }
}

} // verus!
