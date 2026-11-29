// Paper benchmark G1: a warp barrier duplicated into the two arms of a lane-dependent
// branch. Every lane executes one barrier, but each barrier is reached by half the warp.
//   if (threadIdx.x < 16) { if (threadIdx.x == 0) scratch[0] = 1; __syncwarp(); }
//   else                  { __syncwarp(); out[threadIdx.x] = scratch[0]; }
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn dup_site(out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        32 <= out.len(),
{
    let scratch = shared_buf(1);
    if thread_idx() < 16 { //~ ERROR[msg:its condition depends on the thread index]
        if thread_idx() == 0 {
            scratch[0] = thread_idx();
        }
        sync_warp();
    } else {
        sync_warp();
        out[thread_idx()] = scratch[0];
    }
}

} // verus!
