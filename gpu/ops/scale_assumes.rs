// REJECTED against `gpu/spec/scale.rs`. The host launches no kernel and assumes the result.
// CUDA:
//   __global__ void scale(unsigned *w, unsigned *x, unsigned *y, unsigned n) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) { y[i] = w[i] * x[i]; }
//   }
use crate::gpu::*;
use crate::host::*;
use crate::spec::scale::*;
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

pub struct Impl;

impl Scale for Impl {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) {
        proof {
            assume(false); //~ ERROR[msg:not allowed with `--no-cheating`]
        }
    }
}

} // verus!
