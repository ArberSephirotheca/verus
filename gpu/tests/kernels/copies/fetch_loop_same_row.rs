// Both iterations of the loop copy to the same row of the tile: the second copy is issued
// while the first is in flight to those cells. Rejected by the model at the copy.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf) //~ ERROR?[msg:resource limit]
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        8 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * (r / 2)], &x[8 * thread_idx() + 4 * r]); //~ ERROR[async-in-flight] //~ ERROR?[msg:assertion failed]
    }
    cp_async_commit();
    cp_async_wait(0);
}

} // verus!
