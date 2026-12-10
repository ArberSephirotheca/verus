// A float across the lanes of a warp (stage 2 of gpu/rfcs/0011). A shuffle moves 32 bits from
// one lane to another: of a float, its bits (`uint_as_float(shfl_xor(float_as_uint(v), 1))`
// in the expansion). What the other lane sent is not followed, for a float as for an
// integer: the kernel is checked for races and for the participation of every lane.
// CUDA:
//   float v = x[threadIdx.x];
//   v = v + __shfl_xor_sync(0xffffffff, v, 1);
//   v = v + __shfl_sync(0xffffffff, v, 0);
//   out[threadIdx.x] = v;
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pair_sum(x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        64 <= x.len(),
        64 <= out.len(),
{
    let mut v = x[thread_idx()];
    v = v + shfl_xor(v, 1);
    v = v + shfl(v, 0);
    out[thread_idx()] = v;
}

} // verus!
