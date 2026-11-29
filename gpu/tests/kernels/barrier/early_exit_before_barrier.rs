// CUDA: threads beyond n leave before the barrier; the others wait for them forever (or the
// barrier's meaning is lost).
//   if (threadIdx.x >= n) return;
//   __syncthreads();
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    if thread_idx() >= n { //~ ERROR[msg:its condition depends on the thread index]
        return;
    }
    y[thread_idx()] = 1;
    sync_threads();
}

} // verus!
