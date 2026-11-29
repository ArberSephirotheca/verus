// After examples/drf/drf-delin-gridstride.cu of faial-subgroup:
//   int idx = blockIdx.x * blockDim.x + threadIdx.x;
//   int stride = gridDim.x * blockDim.x;
//   int rounded = ((n - 1) / stride + 1) * stride;
//   for (int i = idx; i < rounded; i += stride) {
//     for (int j = 0; j < 4; j++) { int li = i + stride * j; if (li < n) a[li] = 1.0f; }
//     __syncthreads();
//   }
// A barrier inside a loop with a step.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(a: &Buf, n: u32)
    requires
        1 <= n,
        n <= a.len(),
        n <= 1000000,
        grid_dim() * block_dim() <= 1000000,
{
    let idx = block_idx() * block_dim() + thread_idx();
    let stride = grid_dim() * block_dim();
    let rounded = ((n - 1) / stride + 1) * stride;
    for i in (idx..rounded).step_by(stride) { //~ ERROR[msg:capability `stride-barrier`]
        for j in 0..4 {
            let li = i + stride * j;
            if li < n {
                a[li] = thread_idx();
            }
        }
        sync_threads();
    }
}

} // verus!
