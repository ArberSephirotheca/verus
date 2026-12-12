// A pipelined fetch: the tile of the next round is fetched in a loop while this round runs,
// so the copies of a loop are in flight where the outer loop begins an iteration. Rejected
// by name: what the thread has in flight at the head of the outer loop is not stated for
// the copies of a loop yet. (With one copy per round it is: `tiles.rs`.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn ahead(n: u32, x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        (n + 1) * 64 <= x.len(),
{
    let s = shared_buf(64);
    for t in 0..n { //~ ERROR[msg:capability `async-loop`]
        for r in 0..2 {
            cp_async16(&s[8 * thread_idx() + 4 * r], &x[t * 64 + 8 * thread_idx() + 4 * r]);
        }
        cp_async_commit();
        sync_threads();
        cp_async_wait(1);
    }
    cp_async_wait(0);
}

} // verus!
