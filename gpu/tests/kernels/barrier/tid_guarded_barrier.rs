// CUDA (examples/barrier_div): a barrier that only some threads of the block reach.
//   if (threadIdx.x < 16) { __syncthreads(); }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k()
    requires
        grid_dim() == 1,
{
    if thread_idx() < 16 { //~ ERROR[msg:its condition depends on the thread index]
        sync_threads();
    }
}

} // verus!
