// After examples/drf/drf-one-write-per-thread.cu of faial-subgroup:
//   int i = blockIdx.x * blockDim.x + threadIdx.x;
//   out[i] = i;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(out: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    out[i] = i;
}

} // verus!
