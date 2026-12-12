// Copies in two nested loops without barriers: rejected by name. The proofs that the
// expansion writes for them verify with too little to spare; `fetch_loop_two_levels.rs` is
// the same fetch written as one loop.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 4,
        rows >= 1,
        8 * rows <= x.len(),
{
    let s = shared_buf(64);
    for i in 0..2 {
        let g = 2 * thread_idx() + i;
        let inside = g < rows;
        for j in 0..2 {
            cp_async16_zfill(&s[8 * g + 4 * j], &x[if inside { 8 * g + 4 * j } else { 0 }], inside); //~ ERROR[msg:capability `async-loop`]
        }
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
