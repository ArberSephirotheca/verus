// The kernel of `tokens_in_a_vec_host.rs`.
// CUDA:
//   __global__ void bump(unsigned *x) { x[threadIdx.x] = x[threadIdx.x] + 1; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn bump(x: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= x.len(),
{
    x[thread_idx()] = x[thread_idx()].wrapping_add(1);
}

} // verus!
