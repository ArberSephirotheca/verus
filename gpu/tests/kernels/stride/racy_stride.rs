// CUDA: the step is one short of the block size, so thread t + 1 reaches the cells of
// thread t one round later.
//   for (int i = threadIdx.x; i < n; i += blockDim.x - 1) a[i] = i;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, a: &Buf)
    requires
        grid_dim() == 1,
        2 <= block_dim(),
        n <= a.len(),
{
    for i in (thread_idx()..n).step_by(block_dim() - 1) {
        a[i] = i; //~ ERROR[msg:data race: the store at line 16 and the store at line 16 can touch the same cell of `a`]
    }
}

} // verus!
