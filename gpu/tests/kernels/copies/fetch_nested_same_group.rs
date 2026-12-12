// Two nested loops whose inner loop copies both groups of a row to the same four cells: the
// second copy is issued while the first is in flight to them. Rejected at the copy, with the
// name and the sentence of the model's obligation as the message: a copy of 16 bytes in
// nested loops is issued through a function of the expansion that repeats the model's
// preconditions.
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
        let g = 2 * thread_idx() + r;
        for c in 0..2 {
            cp_async16(&s[8 * g + 4 * (c / 2)], &x[8 * g + 4 * c]); //~ ERROR[msg:async-in-flight: access to a cell of a copy of this thread that is in flight] //~ ERROR?[msg:assertion failed]
        }
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
