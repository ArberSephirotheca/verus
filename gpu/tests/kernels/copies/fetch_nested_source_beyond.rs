// Two nested loops that read every row of the thread, also a row beyond the rows of the
// source: without a source size of zero for such a row the copy reads out of bounds.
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
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        for c in 0..2 {
            cp_async16(&s[8 * g + 4 * c], &x[8 * g + 4 * c]); //~ ERROR[msg:bounds: read index out of bounds]
        }
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
