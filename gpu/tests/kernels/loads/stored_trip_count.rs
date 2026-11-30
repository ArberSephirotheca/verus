// A barrier loop whose number of iterations is loaded from a buffer that the kernel stores
// to, at another cell and after the loop.
// CUDA:
//   unsigned rounds = n[0];
//   for (unsigned r = 0; r < rounds; r++) { y[threadIdx.x] = r; __syncthreads(); }
//   if (threadIdx.x == 0) n[1] = 0;
// Every thread loads n[0] in the first phase, where no store falls on it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        2 <= n.len(),
        block_dim() <= y.len(),
{
    let rounds = n[0];
    for r in 0..rounds {
        y[thread_idx()] = r;
        sync_threads();
    }
    if thread_idx() == 0 {
        n[1] = 0;
    }
}

} // verus!
