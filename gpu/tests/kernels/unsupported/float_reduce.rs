// The sum of floats across the lanes of a warp: the model's `reduce_sum` is the wrapping sum
// of integers. In which order a device adds 32 floats is for a rule of the model to say
// (gpu/rfcs/0011).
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
    let w = reduce_sum(v); //~ ERROR[msg:capability `float-operation`]
    out[thread_idx()] = w;
}

} // verus!
