// CUDA (examples/barrier_div): a barrier loop that different threads run different numbers
// of times.
//   for (int i = 0; i < threadIdx.x; i++) { __syncthreads(); }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k()
    requires
        grid_dim() == 1,
{
    for i in 0..thread_idx() { //~ ERROR[msg:its bounds depend on the thread index]
        sync_threads();
    }
}

} // verus!
