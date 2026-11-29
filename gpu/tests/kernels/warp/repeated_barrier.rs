// CUDA (--subgroup-size=32 --block-dim=32):
//   __global__ void repeated_barrier(int *output) {
//     __shared__ int values[32];
//     int value = threadIdx.x;
//     for (int iteration = 0; iteration < 2; ++iteration) {
//       values[threadIdx.x] = value;
//       __syncthreads();
//       value = warp_reduce_sum(values[threadIdx.x]);
//       __syncthreads();
//     }
//     output[threadIdx.x] = value;
//   }
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn repeated_barrier(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() <= output.len(),
{
    let values = shared_buf(32);
    let mut value = thread_idx();
    for iteration in 0..2 {
        values[thread_idx()] = value;
        sync_threads();
        value = reduce_sum(values[thread_idx()]);
        sync_threads();
    }
    output[thread_idx()] = value;
}

pub fn host() {
    let mut dev = Device::new();
    let output = dev.alloc(32);
    repeated_barrier::launch(&mut dev, 1, 32, &output);
}

} // verus!
