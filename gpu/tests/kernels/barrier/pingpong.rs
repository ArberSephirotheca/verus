// CUDA:
//   __global__ void pingpong(int rounds, int *x, int *y) {        // buf[0] = x, buf[1] = y
//     int v = threadIdx.x;
//     for (int r = 0; r < rounds; ++r) {
//       buf[r % 2][threadIdx.x] = v;
//       __syncthreads();
//       v += buf[r % 2][(threadIdx.x + 1) % blockDim.x];
//     }
//   }
// One barrier per iteration: a phase holds the end of one iteration (loads the neighbour's
// cell of one buffer) and the start of the next (stores the own cell of the other buffer).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pingpong(rounds: u32, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
{
    let mut v = thread_idx();
    for r in 0..rounds {
        if r % 2 == 0 {
            x[thread_idx()] = v;
        } else {
            y[thread_idx()] = v;
        }
        sync_threads();
        let neighbour = (thread_idx() + 1) % block_dim();
        if r % 2 == 0 {
            v = v.wrapping_add(x[neighbour]);
        } else {
            v = v.wrapping_add(y[neighbour]);
        }
    }
}

} // verus!
