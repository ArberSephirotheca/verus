// A barrier under a condition that thread 0 of the block staged through shared memory.
// CUDA:
//   __shared__ unsigned s[1];
//   if (threadIdx.x == 0) s[0] = cfg[blockIdx.x];
//   __syncthreads();
//   if (s[0] > 0) __syncthreads();
//   y[blockIdx.x * blockDim.x + threadIdx.x] = threadIdx.x;
// The store to s[0] is one barrier before the loads, so every thread of the block loads the
// same value. Two blocks may decide differently: each has its own s, and a block barrier
// asks only the block to agree.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn staged(cfg: &Buf, y: &Buf)
    requires
        grid_dim() <= cfg.len(),
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let s = shared_buf(1);
    if thread_idx() == 0 {
        s[0] = cfg[block_idx()];
    }
    sync_threads();
    if s[0] > 0 {
        sync_threads();
    }
    y[block_idx() * block_dim() + thread_idx()] = thread_idx();
}

} // verus!
