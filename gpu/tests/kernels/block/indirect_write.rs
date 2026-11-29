// CUDA:
//   __global__ void k(int *a, int *out) { out[a[threadIdx.x]] = threadIdx.x; }
// The cell a thread stores to is a value it loaded: nothing keeps two threads apart.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn scatter(a: &Buf, out: &Buf) //~ ERROR[race-free]
    requires
        grid_dim() == 1,
        block_dim() <= a.len(),
{
    let target = a[thread_idx()];
    if target < 64 {
        out[target] = thread_idx(); //~ ERROR[bounds]
    }
}

} // verus!
