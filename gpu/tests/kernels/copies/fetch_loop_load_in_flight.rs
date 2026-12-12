// The thread loads a cell of a row that its loop is still fetching: the wait comes after the
// load. Rejected by the model at the load.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        block_dim() <= out.len(),
        8 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    out[thread_idx()] = s[8 * thread_idx() + 5]; //~ ERROR[async-in-flight]
    cp_async_wait(0);
}

} // verus!
