// A barrier loop whose number of iterations is loaded from memory.
// CUDA:
//   unsigned n = len[0];
//   for (unsigned i = 0; i < n; i++) { s[threadIdx.x] = i; __syncthreads(); }
// The kernel never stores to len, so every thread runs the loop the same number of times.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rounds(len: &Buf, s: &Buf)
    requires
        grid_dim() == 1,
        1 <= len.len(),
        block_dim() <= s.len(),
{
    let n = len[0];
    for i in 0..n {
        s[thread_idx()] = i;
        sync_threads();
    }
}

} // verus!
