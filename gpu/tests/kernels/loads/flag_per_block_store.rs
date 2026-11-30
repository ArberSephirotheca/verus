// stored_flag_barrier.rs on a grid: every block loads flag[0] and stores to a cell of its
// own, flag[1 + blockIdx.x].
// CUDA:
//   if (flag[0] > 0) __syncthreads();
//   __syncthreads();
//   if (threadIdx.x == 0) flag[1 + blockIdx.x] = threadIdx.x + 7;
// Nothing orders two blocks, so the loads of flag[0] agree only because no block stores to
// that cell in any phase.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        1 + grid_dim() <= flag.len(),
{
    if flag[0] > 0 {
        sync_threads();
    }
    sync_threads();
    if thread_idx() == 0 {
        flag[1 + block_idx()] = thread_idx() + 7;
    }
}

} // verus!
