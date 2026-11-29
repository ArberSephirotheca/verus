// Paper benchmark G3, after examples/barrier_div/convergent-if.cu of faial-subgroup: one
// barrier in each arm of a thread-dependent branch. Every thread executes one barrier, but
// each barrier is reached by part of the block.
//   if (threadIdx.x < 17) { __syncthreads(); } else { __syncthreads(); }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k()
    requires
        grid_dim() == 1,
{
    if thread_idx() < 17 { //~ ERROR[msg:its condition depends on the thread index]
        sync_threads();
    } else {
        sync_threads();
    }
}

} // verus!
