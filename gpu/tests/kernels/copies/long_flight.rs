// A copy that stays in flight over a whole iteration of a loop: the loop commits and waits,
// but its wait leaves the two most recent groups in flight, so the copy that an iteration
// issues is still in flight at the head of the iteration after the next. Rejected by name.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for t in 0..n { //~ ERROR[msg:capability `async-long-flight`]
        cp_async(&s[thread_idx()], &x[thread_idx()]);
        cp_async_commit();
        cp_async_wait(2);
        sync_threads();
    }
    cp_async_wait(0);
}

} // verus!
