// Every block stores to the cells its thread indices name: two blocks meet.
//   __global__ void fill(int *y) { y[threadIdx.x] = 1; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(y: &Buf)
    requires
        block_dim() <= y.len(),
{
    y[thread_idx()] = 1; //~ ERROR[msg:data race between blocks: the store at line 12 and the store at line 12 can touch the same cell of `y`]
}

} // verus!
