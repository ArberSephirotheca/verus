// CUDA: every thread takes every blockDim.x-th cell, starting at its own index.
//   __global__ void k(int n, int *a) {
//     for (int i = threadIdx.x; i < n; i += blockDim.x) a[i] = i;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, a: &Buf)
    requires
        grid_dim() == 1,
        n <= a.len(),
{
    for i in (thread_idx()..n).step_by(block_dim()) {
        a[i] = i;
    }
}

} // verus!
