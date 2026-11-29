// CUDA (--subgroup-size=32 --block-dim=32):
//   __global__ void syncwarp_orders_memory_after_shuffle(int *output) {
//     __shared__ int scratch[1];
//     if (threadIdx.x == 0) { scratch[0] = 1; }
//     int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
//     __syncwarp();
//     output[threadIdx.x] = scratch[0] + value;
//   }
// The store is in warp phase 0, the loads in warp phase 1. A warp barrier orders the
// threads of one warp only, hence the launch fact "one warp per block".
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn syncwarp_orders_memory_after_shuffle(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() <= output.len(),
{
    let scratch = shared_buf(1);
    if thread_idx() == 0 {
        scratch[0] = 1;
    }
    let value = shfl(thread_idx(), 0);
    sync_warp();
    output[thread_idx()] = scratch[0].wrapping_add(value);
}

} // verus!
