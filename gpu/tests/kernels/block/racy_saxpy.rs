// CUDA (examples/drf: racy-saxpy.cu, on one block):
//   __global__ void saxpy(float a, float *x, float *y) {
//     int i = threadIdx.x;
//     y[i] = a*x[i] + y[i + 1];
//   }
// Thread t loads y[t + 1], which thread t + 1 stores in the same phase.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(a: u32, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() + 1 <= y.len(),
{
    let i = thread_idx();
    y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i + 1]); //~ ERROR[msg:data race: the store at line 19 and the load at line 19 can touch the same cell of `y`]
}

} // verus!
