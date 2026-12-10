// A buffer of cells that are neither `u32` nor `f32`: a cell of the model holds 32 bits, and
// 16-bit data is kept as packed pairs in `u32` cells (gpu/rfcs/0011).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf<u16>) //~ ERROR[msg:capability `typed-buffers`]
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
{
    x[thread_idx()] = 1;
}

} // verus!
