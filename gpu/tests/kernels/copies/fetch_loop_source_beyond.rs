// The loop fetches two rows per thread from a buffer that has one row per thread. Rejected
// at the copy: the source is out of bounds.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        4 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]); //~ ERROR[bounds]
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
