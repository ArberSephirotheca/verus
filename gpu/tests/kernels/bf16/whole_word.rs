// The conversion from BF16 takes a pattern of 16 bits: one half of a word. This kernel
// passes the whole cell, which holds two elements. That is an obligation of the model
// (`bf16-pattern`), and it is rejected at the call.
// CUDA: no form (`__bfloat162float` takes a `__nv_bfloat16`, which has 16 bits by its type).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn widen(x: &Buf, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
{
    y[thread_idx()] = bf16_to_f(x[thread_idx()]);  //~ ERROR[bf16-pattern]
}

} // verus!
