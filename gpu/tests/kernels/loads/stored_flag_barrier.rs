// A barrier under a condition loaded from a buffer that the kernel also stores to.
// CUDA:
//   if (flag[0] > 0) __syncthreads();
//   __syncthreads();
//   if (threadIdx.x == 0) flag[1] = 7;
// The store comes two barriers later and to another cell, so the loads of flag[0] agree: the
// guard is the value flag[0] has while the block is in its first phase, and Verus shows at
// the load that no store of the kernel falls on that cell in that phase.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        2 <= flag.len(),
{
    if flag[0] > 0 {
        sync_threads();
    }
    sync_threads();
    if thread_idx() == 0 {
        flag[1] = 7;
    }
}

} // verus!
