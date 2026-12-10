// A float across the lanes of a warp: the model's `shfl_xor` carries a `u32` (stage 2 of
// gpu/rfcs/0011).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        32 <= x.len(),
        32 <= out.len(),
{
    let v = x[thread_idx()];
    let w = shfl_xor(v, 1); //~ ERROR[msg:capability `float-operation`]
    out[thread_idx()] = w;
}

} // verus!
