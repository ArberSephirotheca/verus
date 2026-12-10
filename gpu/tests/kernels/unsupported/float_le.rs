// `<=` on floats: the model names `<` (`setp.lt.f32`) and no other comparison. `a <= b` is
// not the negation of `b < a` when an operand is a NaN, so it is not rewritten.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(lo: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let v = x[thread_idx()];
    if v <= lo { //~ ERROR[msg:capability `float-operation`]
        out[thread_idx()] = lo;
    }
}

} // verus!
