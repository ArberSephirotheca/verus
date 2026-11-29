// After examples/drf/racy-shared-block-only.cu of faial-subgroup:
//   __shared__ int tile[64];
//   tile[0] = threadIdx.x;
//   A[blockIdx.x * blockDim.x + threadIdx.x] = threadIdx.x;
// The threads of one block race on tile[0]; two blocks do not meet.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(a: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= a.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let tile = shared_buf(64);
    tile[0] = thread_idx(); //~ ERROR[msg:can touch the same cell of `tile` from two threads in the same phase]
    a[block_idx() * block_dim() + thread_idx()] = thread_idx();
}

} // verus!
