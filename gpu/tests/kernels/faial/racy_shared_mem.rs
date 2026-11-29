// After examples/drf/racy-shared-mem.cu of faial-subgroup:
//   __shared__ float y[1024];
//   int i = blockIdx.x*blockDim.x + threadIdx.x;
//   if (i < n) y[i] = a*x[i] + y[i + 1];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, a: u32, x: &Buf)
    requires
        n < 1024,
        n <= x.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let y = shared_buf(1024);
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i + 1]); //~ ERROR[msg:can touch the same cell of `y` from two threads in the same phase]
    }
}

} // verus!
