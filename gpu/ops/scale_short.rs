// REJECTED against `gpu/spec/scale.rs`. The host launches the blocks that `n` fills completely
// and forgets the last, partly filled one: the cells of that block are not written.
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
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) { //~ ERROR[postcondition]
        if n == 0 {
            return;
        }
        let grid: u32 = n / 256;
        if grid == 0 {
            return;
        }
        scale::launch(dev, grid, 256, w, x, y, n);
    }
}

} // verus!
