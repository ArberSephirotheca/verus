// SD1  The new operation in a `kernel fn`, run on a device (./device.py, not an item of run.sh).
//
//   __global__ void roots(const float *x, float *y) { y[threadIdx.x] = sqrtf(x[threadIdx.x]); }
//
// The expansion does not know `f_sqrt` yet, so the launch says nothing about `y`: the kernel
// is checked for races and bounds, compiled by rustc to `sqrt.rn.f32`, and run. With --trace
// the host prints what it loads: the roots of 2, 9, 0.1 and of the smallest float above 1.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn roots(x: &Buf<f32>, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
{
    let v = x[thread_idx()];
    y[thread_idx()] = f_sqrt(v);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    dev.upload(&x, 0, float_as_uint(2.0));
    dev.upload(&x, 1, float_as_uint(9.0));
    dev.upload(&x, 2, float_as_uint(0.1));
    dev.upload(&x, 3, 0x3f80_0001);
    roots::launch(&mut dev, 1, 4, &x, &y);
    let _a = dev.download(&y, 0);
    let _b = dev.download(&y, 1);
    let _c = dev.download(&y, 2);
    let _d = dev.download(&y, 3);
}

} // verus!
