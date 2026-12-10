// The kernel of saxpy.rs, and a host that claims the sum with its operands exchanged. On a
// device the two are the same number; the model names the operation that the kernel applied
// and gives it no law, so the claim is not what the launch says, and it is rejected.
// CUDA:
//   y[threadIdx.x] = a * x[threadIdx.x] + y[threadIdx.x];     (float a, float *x, float *y)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(a: f32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
{
    y[thread_idx()] = a * x[thread_idx()] + y[thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    dev.upload(&x, 0, float_as_uint(1.0));
    dev.upload(&x, 1, float_as_uint(2.0));
    dev.upload(&y, 0, float_as_uint(3.0));
    dev.upload(&y, 1, float_as_uint(4.0));
    saxpy::launch(&mut dev, 1, 2, 2.0, &x, &y);
    assert(saxpy::y_cell(0, 1));
    let r = uint_as_float(dev.download(&y, 1));
    assert(r == fadd(4.0f32, fmul(2.0f32, 2.0f32))); //~ ERROR[msg:assertion failed]
}

} // verus!
