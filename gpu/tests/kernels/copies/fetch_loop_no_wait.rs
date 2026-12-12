// The copies of the loop are committed and never waited for: the thread ends with copies in
// flight.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf) //~ ERROR[async-awaited]
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        8 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
}

} // verus!
