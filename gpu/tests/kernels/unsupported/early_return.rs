// An early exit.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    if thread_idx() >= n {
        return; //~ ERROR[msg:capability `early-exit`]
    }
    y[thread_idx()] = 1;
}

} // verus!
