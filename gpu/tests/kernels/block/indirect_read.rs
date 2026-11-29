// CUDA:
//   __global__ void k(int *idx, int *x, int *out) { out[threadIdx.x] = x[idx[threadIdx.x]]; }
// A load at an index that was loaded: any cell of x, but nobody stores to x.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gather(n: u32, idx: &Buf, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= idx.len(),
        block_dim() <= out.len(),
        n == x.len(),
{
    let j = idx[thread_idx()];
    if j < n {
        out[thread_idx()] = x[j];
    }
}

} // verus!
