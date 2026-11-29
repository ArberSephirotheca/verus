// CUDA (--subgroup-size=32 --block-dim=32):
//   __global__ void shuffle_does_not_order_memory(int *output) {
//     __shared__ int scratch[1];
//     if (threadIdx.x == 0) { scratch[0] = 1; }
//     int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
//     output[threadIdx.x] = scratch[0] + value;
//   }
// A shuffle orders no memory access: the store and the loads are in the same phase.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn shuffle_does_not_order_memory(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() <= output.len(),
{
    let scratch = shared_buf(1);
    if thread_idx() == 0 {
        scratch[0] = 1; //~ ERROR[msg:can touch the same cell of `scratch` from two threads in the same phase]
    }
    let value = shfl(thread_idx(), 0);
    output[thread_idx()] = scratch[0].wrapping_add(value);
}

} // verus!
