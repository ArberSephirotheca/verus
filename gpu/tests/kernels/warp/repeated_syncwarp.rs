// CUDA (--subgroup-size=32 --block-dim=32):
//   __global__ void repeated_syncwarp(int *output) {
//     int value = threadIdx.x;
//     for (int iteration = 0; iteration < 2; ++iteration) {
//       value = warp_reduce_sum(value);
//       __syncwarp();
//     }
//     output[threadIdx.x] = value;
//   }
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn repeated_syncwarp(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= output.len(),
{
    let mut value = thread_idx();
    for iteration in 0..2 {
        value = reduce_sum(value);
        sync_warp();
    }
    output[thread_idx()] = value;
}

} // verus!
