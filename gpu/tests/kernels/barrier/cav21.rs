// CUDA (the barrier-phased example of the CAV'21 paper):
//   __global__ void saxpy(int N, float a, float *x, float *y) {
//     for (int r = 0; r < N; r++) {
//       for (int i = 0; i < N; i++) { y[threadIdx.x] = a*x[threadIdx.x]; }
//       __syncthreads();
//       for (int j = 0; j < N; j++) { x[threadIdx.x] = y[threadIdx.x + j]; }
//       __syncthreads();
//     }
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn cav21(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() + n <= y.len(),
        block_dim() + n <= u32::MAX,
{
    for r in 0..n {
        for i in 0..n {
            y[thread_idx()] = a.wrapping_mul(x[thread_idx()]);
        }
        sync_threads();
        for j in 0..n {
            x[thread_idx()] = y[thread_idx() + j];
        }
        sync_threads();
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let y = dev.alloc(128);
    cav21::launch(&mut dev, 1, 64, 5, 3, &x, &y);
}

} // verus!
