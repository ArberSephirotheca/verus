// CUDA: the usual guard at the top of a kernel.
//   __global__ void fill(int n, int *y) {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= n) return;
//     y[i] = i;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, y: &Buf)
    requires
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i >= n {
        return;
    }
    y[i] = i;
}

} // verus!
