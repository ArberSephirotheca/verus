// After examples/drf/racy-loop-sync-assume.cu of faial-subgroup:
//   __shared__ int A[256];
//   for (int i = 0; i < n; i++) { __syncthreads(); A[i] = threadIdx.x; }
// After each barrier every thread stores its own index to the same cell.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32)
    requires
        grid_dim() == 1,
        n <= 256,
{
    let a = shared_buf(256);
    for i in 0..n {
        sync_threads();
        a[i] = thread_idx(); //~ ERROR[msg:can touch the same cell of `a` from two threads in the same phase]
    }
}

} // verus!
