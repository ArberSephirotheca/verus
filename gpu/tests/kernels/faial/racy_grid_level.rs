// After examples/drf/racy-grid-level.cu of faial-subgroup:
//   int i = threadIdx.x;
//   if (i < n) y[i] = a*x[i] + y[i];
// Race free inside one block; two blocks store to the same cells.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
{
    let i = thread_idx();
    if i < n {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i]); //~ ERROR[msg:can touch the same cell of `y` from two blocks]
    }
}

} // verus!
