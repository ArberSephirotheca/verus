// After examples/drf/drf-ternary-guarded-read.cu of faial-subgroup:
//   int tid = blockIdx.x * blockDim.x + threadIdx.x;
//   if (tid > n) s[tid - 1] = 1.0f;
//   float v = (tid < n) ? s[tid] : 0.0f;
//   out[tid] = v;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, out: &Buf, s: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= s.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let tid = block_idx() * block_dim() + thread_idx();
    if tid > n {
        s[tid - 1] = 1;
    }
    let v = if tid < n { s[tid] } else { 0 };
    out[tid] = v;
}

} // verus!
