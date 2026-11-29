// An exit from inside a loop.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    for j in 0..n {
        if j == thread_idx() {
            return; //~ ERROR[msg:capability `early-exit`]
        }
    }
    y[thread_idx()] = 1;
}

} // verus!
