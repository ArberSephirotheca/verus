// The kernel of gather.rs with a clause that allows one page too many, `pt[i] <= 4`: `kv`
// has four pages, and the load through the table is not shown to be in bounds.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
    requires
        grid_dim() <= 2,
        block_dim() == 64,
        pt.len() == 8,
        kv.len() == 4 * 8,
        out.len() == 2 * 64,
        forall|i: int| 0 <= i < 8 ==> pt[i] <= 4,
{
    let r = thread_idx() / 8;
    let c = thread_idx() % 8;
    out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c]; //~ ERROR[bounds]
}

} // verus!
