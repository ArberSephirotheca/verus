// A block of one warp: a warp barrier orders thread 0's store to g[0] before every load of
// it, and a block barrier depends on the loaded value.
// CUDA:
//   if (threadIdx.x == 0) g[0] = threadIdx.x + 1;
//   __syncwarp();
//   if (g[0] > 0) __syncthreads();
// With one warp the lanes do agree. The model names the value of a cell for a block only
// when no thread of the block stores to it in the whole block phase, and here one does, in
// an earlier warp phase: the value is the warp's (`run.stable`), which the block schedule
// cannot mention. Listed in DISAGREEMENTS.md.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(g: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        1 <= g.len(),
{
    if thread_idx() == 0 {
        g[0] = thread_idx() + 1;
    }
    sync_warp();
    if g[0] > 0 { //~ ERROR[msg:so every thread of the block must get the same value]
        sync_threads();
    }
}

} // verus!
