// CUDA: every thread of the block leaves, or none.
//   if (n == 0) return;
//   y[threadIdx.x] = n;
//   __syncthreads();
//   out[threadIdx.x] = y[(threadIdx.x + 1) % blockDim.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, y: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    if n == 0 {
        return;
    }
    y[thread_idx()] = n;
    sync_threads();
    out[thread_idx()] = y[(thread_idx() + 1) % block_dim()];
}

} // verus!
