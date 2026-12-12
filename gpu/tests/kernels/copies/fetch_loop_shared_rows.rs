// The rows of two threads overlap: thread t fetches rows t and t + 1, so the second copy of
// a thread and the first copy of the next are in flight to the same cells. A data race.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        8 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[4 * (thread_idx() + r)], &x[4 * (thread_idx() + r)]); //~ ERROR[msg:can be in flight on the same cell of `s` from two threads at the same time]
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
