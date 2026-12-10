// A loop over the tiles of `x` that fetches one tile ahead: while the block works on tile t,
// the copy of tile t + 1 is in flight to the other half of the shared memory. A copy is in
// flight across the back edge of the loop, and across the barrier in the middle of it.
// CUDA:
//   __shared__ unsigned s0[64], s1[64];
//   unsigned acc = 0;
//   cp_async(&s0[threadIdx.x], &x[threadIdx.x]);                         // tile 0
//   cp_async_commit();
//   for (unsigned t = 0; t < n; t++) {
//     if (t + 1 < n) {                                                   // tile t + 1, ahead
//       if ((t + 1) % 2 == 0) cp_async(&s0[threadIdx.x], &x[(t + 1) * 64 + threadIdx.x]);
//       else                  cp_async(&s1[threadIdx.x], &x[(t + 1) * 64 + threadIdx.x]);
//     }
//     cp_async_commit();
//     cp_async_wait(1);                                                  // tile t is complete
//     __syncthreads();
//     acc += (t % 2 == 0) ? s0[(threadIdx.x + 1) % 64] : s1[(threadIdx.x + 1) % 64];
//     __syncthreads();                                                   // before the half is reused
//   }
//   out[blockIdx.x * 64 + threadIdx.x] = acc;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tiles(n: u32, x: &Buf, out: &Buf)
    requires
        block_dim() == 64,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        grid_dim() * 64 <= out.len(),
        grid_dim() * 64 <= u32::MAX,
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    cp_async(&s0[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
    for t in 0..n {
        if t + 1 < n {
            if (t + 1) % 2 == 0 {
                cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
            } else {
                cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
            }
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s0[(thread_idx() + 1) % 64]);
        } else {
            acc = acc.wrapping_add(s1[(thread_idx() + 1) % 64]);
        }
        sync_threads();
    }
    out[block_idx() * 64 + thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(640);
    let out = dev.alloc(128);
    tiles::launch(&mut dev, 2, 64, 10, &x, &out);
}

} // verus!
