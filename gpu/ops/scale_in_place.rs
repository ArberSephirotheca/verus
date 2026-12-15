// REJECTED against `gpu/spec/scale.rs`. Every product is right and is shown to be, and `x` is
// not what it was: one kernel multiplies in place, a second one copies the result to `y`.
// Of the three clauses of the specification the host function fails one, the one that says
// that only `y` changes.
// CUDA:
//   __global__ void scale(unsigned *w, unsigned *x, unsigned n) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) { x[i] = w[i] * x[i]; }
//   }
//   __global__ void copy(unsigned *x, unsigned *y, unsigned n) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) { y[i] = x[i]; }
//   }
use crate::gpu::*;
use crate::host::*;
use crate::spec::scale::*;
use vstd::prelude::*;

verus! {

kernel fn scale(w: &Buf, x: &Buf, n: u32)
    requires
        n <= w.len(),
        n <= x.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        x[i] = w[i].wrapping_mul(x[i]);
    }
}

kernel fn copy(x: &Buf, y: &Buf, n: u32)
    requires
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = x[i];
    }
}

pub struct Impl;

impl Scale for Impl {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) { //~ ERROR[postcondition]
        if n == 0 {
            return;
        }
        let grid: u32 = (n - 1) / 256 + 1;
        scale::launch(dev, grid, 256, w, x, n);
        let ghost mid = *dev;
        proof {
            assert forall|i: int| 0 <= i < n implies #[trigger] mid.mem(x.id(), i) == wmul(
                old(dev).mem(w.id(), i),
                old(dev).mem(x.id(), i),
            ) by {
                assert(scale::x_cell((i / 256) as nat, (i % 256) as nat));
            }
        }
        copy::launch(dev, grid, 256, x, y, n);
        proof {
            assert forall|i: int| 0 <= i < n implies #[trigger] dev.mem(y.id(), i) == mid.mem(x.id(), i) by {
                assert(copy::y_cell((i / 256) as nat, (i % 256) as nat));
            }
        }
    }
}

} // verus!
