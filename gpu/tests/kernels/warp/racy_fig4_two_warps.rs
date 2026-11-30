// The kernel of fig4_memory_guard.rs launched with two warps. A warp barrier orders the
// lanes of one warp only: thread 0 stores to g[0] in the block phase in which the lanes of
// the second warp load it, so their guard is not a value they can agree on (and the store
// and their loads race).
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn memory_guard(g: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        1 <= g.len(),
{
    let r = g[0]; //~ ERROR[msg:so every lane of the warp must get the same value]
    if r == 0 {
        sync_warp();
        if thread_idx() == 0 {
            g[0] = thread_idx() + 1; //~ ERROR[msg:can touch the same cell of `g` from two threads in the same phase]
        }
    }
}

} // verus!
