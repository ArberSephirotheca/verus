// An early exit with an `else` whose block binds a name that the rest of the body uses too.
// The binding ends with the block: thread 0 returns, and every other thread stores to cell
// 0, the `i` of the kernel's first line.
// CUDA:
//   unsigned i = 0;
//   if (threadIdx.x == 0) { return; } else { unsigned i = threadIdx.x; }
//   output[i] = threadIdx.x;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn shadow(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        output.len() >= 32,
{
    let i = 0u32;
    if thread_idx() == 0 {
        return;
    } else {
        let i = thread_idx();
    }
    output[i] = thread_idx(); //~ ERROR[msg:can touch the same cell of `output` from two threads in the same phase]
}

} // verus!
