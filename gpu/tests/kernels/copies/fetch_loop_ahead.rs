// A fetch that runs ahead with one shared array for every tile: a round issues the copies
// of its tile while those of the round before are still in flight to the same cells
// (`cp_async_wait(1)` leaves the most recent group in flight, and comes after the copies of
// the round). Rejected by the model at the copy: its cells are cells of copies of this
// thread that are in flight. (With an array for the tile in flight and another for the
// tile in use the kernel verifies: `fetch_ahead_two_halves.rs`.)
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
    for t in 0..n {
        for r in 0..2 {
            cp_async16(&s[8 * thread_idx() + 4 * r], &x[t * 64 + 8 * thread_idx() + 4 * r]); //~ ERROR[msg:async-in-flight: access to a cell of a copy of this thread that is in flight]
        }
        cp_async_commit();
        sync_threads();
        cp_async_wait(1);
    }
    cp_async_wait(0);
}

} // verus!
