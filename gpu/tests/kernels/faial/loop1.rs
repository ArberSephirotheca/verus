// After examples/drf/drf-loop1.cu of faial-subgroup:
//   __requires (n > 0);
//   int i = blockIdx.x*blockDim.x + threadIdx.x;
//   float f = 0.0f;
//   y[0] = 0;
//   for (int j = 1; j < n; j++) { f += y[j]; }
//   y[i + n] = f;
// Every thread stores the literal 0 to y[0].
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, y: &Buf)
    requires
        n > 0,
        block_idx() * block_dim() + block_dim() + n <= y.len(),
        block_idx() * block_dim() + block_dim() + n <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    let mut f: u32 = 0;
    y[0] = 0; //~ ERROR[msg:can touch the same cell of `y` from two threads in the same phase] //~ ERROR[msg:can touch the same cell of `y` from two blocks]
    for j in 1..n {
        f = f.wrapping_add(y[j]);
    }
    y[i + n] = f;
}

} // verus!
