// A commit under a condition: which group a copy is of would depend on the thread. Rejected
// by name; `cp_async` itself may be under a condition (guarded_copy.rs).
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
    cp_async(&s[thread_idx()], &x[thread_idx()]);
    if thread_idx() < n {
        cp_async_commit(); //~ ERROR[msg:capability `async-conditional`]
    }
    cp_async_wait(0);
}

} // verus!
