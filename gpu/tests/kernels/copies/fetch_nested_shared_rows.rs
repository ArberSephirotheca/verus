// Two nested loops in which a thread fetches its row and the row of the next thread: two
// threads have a copy in flight to the same cells at the same time. A data race.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 4,
        x.len() == 64,
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = thread_idx() + r;
        for c in 0..2 {
            cp_async16(&s[8 * g + 4 * c], &x[8 * g + 4 * c]); //~ ERROR[msg:can be in flight on the same cell of `s` from two threads at the same time]
        }
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
