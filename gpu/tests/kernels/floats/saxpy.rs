// Floats (gpu/rfcs/0011). The cells of the two buffers are `f32`, and so is the factor. The
// host learns which operations of the device were applied to which of the values it
// uploaded, in which order: `y[t] == fadd(fmul(a, x[t]), y[t])`. It does not learn a number:
// the model does not say what `fmul(2.0, 2.0)` is.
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
    assert(saxpy::y_cell(0, 1));  // block 0, thread 1
    let r = uint_as_float(dev.download(&y, 1));
    assert(r == fadd(fmul(2.0f32, 2.0f32), 4.0f32));
}

} // verus!
