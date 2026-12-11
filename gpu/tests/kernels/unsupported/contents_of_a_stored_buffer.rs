// A clause of the launch contract about a buffer that the kernel stores to (gpu/rfcs/0013).
// What the contract says of a cell is a fact about every load of it, which is true of a
// buffer that nobody stores to. Of this one it would be true of the first load only.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn bump(x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        forall|i: int| 0 <= i < x.len() ==> x[i] < 1000, //~ ERROR[msg:capability `stored-contents`]
{
    x[thread_idx()] = x[thread_idx()] + 1;
}

} // verus!
