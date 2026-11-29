// CUDA: the grid-stride loop.
//   __global__ void k(int n, int *a) {
//     for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
//       a[i] = i;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, a: &Buf)
    requires
        n <= a.len(),
        grid_dim() * block_dim() <= u32::MAX,
        block_idx() * block_dim() + block_dim() <= grid_dim() * block_dim(),
{
    for i in (block_idx() * block_dim() + thread_idx()..n).step_by(block_dim() * grid_dim()) {
        a[i] = i;
    }
}

} // verus!
