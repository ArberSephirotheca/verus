// A barrier under a condition that every thread of the block evaluates the same way.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn relax(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    x[thread_idx()] = 1;
    if n > 4 {
        sync_threads();
        let neighbour = (thread_idx() + 1) % block_dim();
        out[thread_idx()] = x[neighbour];
    }
}

} // verus!
