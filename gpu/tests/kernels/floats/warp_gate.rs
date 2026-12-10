// A shuffle of floats under a comparison of floats. Every lane of a warp loads the same cell
// of `temp`, which the kernel never stores to, so the lanes of a warp take the branch the
// same way. (Two warps load two cells and may differ: that is fine for a warp collective.)
// CUDA:
//   float v = x[threadIdx.x];
//   if (temp[threadIdx.x / 32] > 0.0f) v = v + __shfl_xor_sync(0xffffffff, v, 1);
//   out[threadIdx.x] = v;
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gated_pairs(temp: &Buf<f32>, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        2 <= temp.len(),
        64 <= x.len(),
        64 <= out.len(),
{
    let mut v = x[thread_idx()];
    if temp[thread_idx() / 32] > 0.0 {
        v = v + shfl_xor(v, 1);
    }
    out[thread_idx()] = v;
}

} // verus!
