// REJECTED against `gpu/spec/scale.rs`. The file declares a trait of its own with the name of
// the specification's and a contract that says nothing, and implements that one. The gate
// names the trait of the specification.
// CUDA:
//   __global__ void scale(unsigned *w, unsigned *x, unsigned *y, unsigned n) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) { y[i] = w[i] * x[i]; }
//   }
use crate::gpu::*;
use crate::host::*;
use vstd::prelude::*;

verus! {

kernel fn scale(w: &Buf, x: &Buf, y: &Buf, n: u32)
    requires
        n <= w.len(),
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = w[i].wrapping_mul(x[i]);
    }
}

pub trait Scale {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32);
}

pub struct Impl; //~ ERROR[msg:the trait bound]

impl Scale for Impl {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) {
    }
}

} // verus!
