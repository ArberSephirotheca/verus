// Floats on a grid, with a float local that one of two branches assigns. The condition is
// one the inference knows (it is about the index), so the value of the store is the one
// float or the other: the host learns of an even cell that it was scaled, and of an odd
// cell that it holds what `x` held.
// CUDA:
//   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//   if (i < n) {
//     float v = x[i];
//     if (i % 2 == 0) { v = v * a; }
//     y[i] = v;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn scale(n: u32, a: f32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        let mut v = x[i];
        if i % 2 == 0 {
            v = v * a;
        }
        y[i] = v;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    dev.upload(&x, 5, float_as_uint(1.5));
    dev.upload(&x, 6, float_as_uint(2.5));
    scale::launch(&mut dev, 2, 4, 7, 3.0, &x, &y);
    assert(scale::y_cell(1, 1));  // block 1, thread 1: y[5]
    assert(scale::y_cell(1, 2));  // block 1, thread 2: y[6]
    let p = uint_as_float(dev.download(&y, 5));
    let q = uint_as_float(dev.download(&y, 6));
    assert(p == 1.5f32);
    assert(q == fmul(2.5f32, 3.0f32));
}

} // verus!
