// After examples/drf/racy-and1-even.cu of faial-subgroup (--blockDim=3):
//   int i = threadIdx.x;
//   if (!(i & 1)) y[0] = i;
// Threads 0 and 2 are even.
//@ oracle: --block-dim=3
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 3,
        1 <= y.len(),
{
    let i = thread_idx();
    if !(i & 1 != 0) {
        y[0] = i; //~ ERROR[msg:can touch the same cell of `y` from two threads in the same phase]
    }
}

} // verus!
