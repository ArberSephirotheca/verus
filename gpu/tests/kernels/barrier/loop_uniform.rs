// CUDA (examples/barrier_div/loop-uniform.cu):
//   __global__ void k(int K) { for (int i = 0; i < K; i++) { __syncthreads(); } }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(count: u32)
    requires
        grid_dim() == 1,
{
    for i in 0..count {
        sync_threads();
    }
}

} // verus!
