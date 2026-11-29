// After examples/drf/drf-loop-aligned-1.cu of faial-subgroup:
//   __requires (n > 0);
//   int i = blockIdx.x*blockDim.x + threadIdx.x;
//   float f = 0.0f;
//   y[i] = 0.0;
//   __syncthreads();
//   for (int j = 1; j < n; j++) { f += y[j]; __syncthreads(); }
//   y[i + 1] = 0.0;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        n > 0,
        n <= y.len(),
        block_idx() * block_dim() + block_dim() + 1 <= y.len(),
        block_idx() * block_dim() + block_dim() + 1 <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    let mut f: u32 = 0;
    y[i] = 0;
    sync_threads();
    for j in 1..n {
        f = f.wrapping_add(y[j]);
        sync_threads();
    }
    y[i + 1] = 0;
}

} // verus!
