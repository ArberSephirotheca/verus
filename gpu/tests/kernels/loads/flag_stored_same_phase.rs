// A barrier under a condition loaded from a cell that a thread stores to in the same phase.
// CUDA:
//   if (threadIdx.x == 0) flag[0] = threadIdx.x + 7;
//   if (flag[0] > 0) __syncthreads();
// The threads that load flag[0] before thread 0's store and those that load it after may see
// different values and disagree on the barrier (and the store races with the loads).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        1 <= flag.len(),
{
    if thread_idx() == 0 {
        flag[0] = thread_idx() + 7; //~ ERROR[msg:can touch the same cell of `flag` from two threads in the same phase]
    }
    if flag[0] > 0 { //~ ERROR[msg:so every thread of the block must get the same value]
        sync_threads();
    }
}

} // verus!
