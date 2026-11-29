// CUDA: a warp barrier that only some lanes reach.
//   __global__ void guarded_syncwarp() { if (threadIdx.x < 16) { __syncwarp(); } }
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn guarded_syncwarp()
    requires
        grid_dim() == 1,
{
    if thread_idx() < 16 { //~ ERROR[msg:its condition depends on the thread index]
        sync_warp();
    }
}

} // verus!
