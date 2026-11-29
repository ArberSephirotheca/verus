// After examples/drf/drf-cond-assign.cu of faial-subgroup:
//   int i = blockIdx.x * blockDim.x + threadIdx.x;
//   int idx = i;
//   if (flag) { idx = i + n; }
//   dst[idx] = 0;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, flag: bool, dst: &Buf)
    requires
        block_idx() * block_dim() + block_dim() + n <= dst.len(),
        block_idx() * block_dim() + block_dim() + n <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    let mut idx = i;
    if flag {
        idx = i + n;
    }
    dst[idx] = 0;
}

} // verus!
