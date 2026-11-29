// CUDA: the sum of a warp's values by shuffles, the reduction of RMSNorm and softmax kernels.
//   int v = x[threadIdx.x];
//   for (int offset = 16; offset > 0; offset /= 2)
//     v += __shfl_xor_sync(0xffffffff, v, offset);
//   out[threadIdx.x] = v;
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn warp_sum(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        32 <= x.len(),
        32 <= out.len(),
{
    let mut v = x[thread_idx()];
    let mut offset: u32 = 16;
    while offset > 0 {
        v = v.wrapping_add(shfl_xor(v, offset));
        offset = offset / 2;
    }
    out[thread_idx()] = v;
}

} // verus!
