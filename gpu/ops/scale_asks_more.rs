// REJECTED against `gpu/spec/scale.rs`. The implementation wants whole blocks only and says so
// in a `requires` of its own. What an implementation may assume is the specification's to
// say: Verus refuses a `requires` on the method of an implementation.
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
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) //~ ERROR[msg:trait method implementation cannot declare]
        requires
            n % 256 == 0,
    {
        if n == 0 {
            return;
        }
        let grid: u32 = (n - 1) / 256 + 1;
        scale::launch(dev, grid, 256, w, x, y, n);
        proof {
            assert forall|i: int| 0 <= i < n implies #[trigger] dev.mem(y.id(), i) == wmul(
                old(dev).mem(w.id(), i),
                old(dev).mem(x.id(), i),
            ) by {
                assert(scale::y_cell((i / 256) as nat, (i % 256) as nat));
            }
        }
    }
}

} // verus!
