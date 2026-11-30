// A barrier under a condition loaded from a buffer that the kernel also stores to.
// CUDA:
//   if (flag[0] > 0) __syncthreads();
//   __syncthreads();
//   if (threadIdx.x == 0) flag[1] = 7;
// The store comes two barriers later and to another cell, so the loads of flag[0] agree.
// The inference does not look that far: a value loaded from a buffer the kernel stores to
// somewhere is not a value it knows.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        2 <= flag.len(),
{
    if flag[0] > 0 { //~ ERROR[msg:the value of its condition is not known to the kernel inference]
        sync_threads();
    }
    sync_threads();
    if thread_idx() == 0 {
        flag[1] = 7;
    }
}

} // verus!
