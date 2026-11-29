// CUDA (--subgroup-size=32 --block-dim=32):
//   __global__ void repeated_barrier_sites(int iterations, int *output) {
//     __shared__ int row_state[1];
//     if (threadIdx.x == 0) { row_state[0] = 0; }
//     __syncthreads();
//     int value = 0;
//     for (int iteration = 0; iteration < iterations; ++iteration) {
//       int previous = row_state[0];
//       value = warp_reduce_sum(previous + threadIdx.x);
//       if (threadIdx.x == 0) { row_state[0] = value; }
//       __syncthreads();
//     }
//     output[threadIdx.x] = value;
//   }
// In every iteration all threads load row_state[0] and thread 0 stores it, with only a
// reduction in between.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn repeated_barrier_sites(iterations: u32, output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() <= output.len(),
{
    let row_state = shared_buf(1);
    if thread_idx() == 0 {
        row_state[0] = 0;
    }
    sync_threads();
    let mut value = 0;
    for iteration in 0..iterations {
        let previous = row_state[0];
        value = reduce_sum(previous.wrapping_add(thread_idx()));
        if thread_idx() == 0 {
            row_state[0] = value; //~ ERROR[msg:can touch the same cell of `row_state` from two threads in the same phase]
        }
        sync_threads();
    }
    output[thread_idx()] = value;
}

} // verus!
