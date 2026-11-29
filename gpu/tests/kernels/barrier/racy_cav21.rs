// CUDA (the CAV'21 example with its second barrier removed):
//   for (int r = 0; r < N; r++) {
//     for (int i = 0; i < N; i++) { y[threadIdx.x] = a*x[threadIdx.x]; }
//     __syncthreads();
//     for (int j = 0; j < N; j++) { x[threadIdx.x] = y[threadIdx.x + j]; }
//   }
// With one barrier per iteration, the end of iteration r and the start of iteration r + 1
// are in the same phase: the load of y[t2 + j] meets the store to y[t1].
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
            y[thread_idx()] = a.wrapping_mul(x[thread_idx()]); //~ ERROR[msg:data race: the store at line 23 and the load at line 27 can touch the same cell of `y`]
        }
        sync_threads();
        for j in 0..n {
            x[thread_idx()] = y[thread_idx() + j];
        }
    }
}

} // verus!
