// Paper benchmark S3 (racy): the ping-pong loop with ONE buffer.
//   int v = threadIdx.x;
//   for (int r = 0; r < rounds; ++r) {
//     a[threadIdx.x] = v;
//     __syncthreads();
//     v += a[(threadIdx.x + 1) % blockDim.x];
//   }
// Inside one iteration the store and the load are separated by the barrier, but the end of
// iteration r and the start of iteration r + 1 are in one phase: thread t loads a[t + 1]
// while thread t + 1 overwrites it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn relax(rounds: u32, a: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= a.len(),
{
    let mut v = thread_idx();
    for r in 0..rounds {
        a[thread_idx()] = v; //~ ERROR[msg:can touch the same cell of `a` from two threads in the same phase]
        sync_threads();
        v = v.wrapping_add(a[(thread_idx() + 1) % block_dim()]);
    }
}

} // verus!
