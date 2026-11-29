// After examples/drf/racy-loop1.cu of faial-subgroup:
//   int i = blockIdx.x*blockDim.x + threadIdx.x;
//   float f = 0.0f;
//   for (int j = 0; j <= n; j++) { f += y[j]; }
//   y[i + n] = f;
// The loop loads y[n], which the thread with i == 0 stores.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() + n <= y.len(),
        block_idx() * block_dim() + block_dim() + n <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    let mut f: u32 = 0;
    for j in 0..n + 1 {
        f = f.wrapping_add(y[j]);
    }
    y[i + n] = f; //~ ERROR[msg:can touch the same cell of `y` from two threads in the same phase] //~ ERROR[msg:can touch the same cell of `y` from two blocks]
}

} // verus!
