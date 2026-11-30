// A barrier under a condition that every thread loads from a cell of its own.
// CUDA:
//   if (flag[threadIdx.x] > 0) __syncthreads();
// The value is known to the inference, and it is not the same for the threads of the block.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= flag.len(),
{
    if flag[thread_idx()] > 0 { //~ ERROR[msg:its condition depends on the thread index]
        sync_threads();
    }
}

} // verus!
