// After examples/drf/racy-mutation.cu of faial-subgroup:
//   int i = blockIdx.x*blockDim.x + threadIdx.x;
//   int flag = 0;
//   if (i % 2) { flag = 1; }
//   y[i] = a*x[i];
//   if (flag) { y[i + 1] = a*x[i]; }
// An odd thread also stores to the cell of its right neighbour.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(a: u32, x: &Buf, y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() + 1 <= y.len(),
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() + 1 <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    let mut flag: u32 = 0;
    if i % 2 != 0 {
        flag = 1;
    }
    y[i] = a.wrapping_mul(x[i]); //~ ERROR[msg:can touch the same cell of `y` from two threads in the same phase] //~ ERROR[msg:can touch the same cell of `y` from two blocks]
    if flag != 0 {
        y[i + 1] = a.wrapping_mul(x[i]);
    }
}

} // verus!
