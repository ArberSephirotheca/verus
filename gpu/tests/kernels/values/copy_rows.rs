// A loop that loads and stores: every thread copies its row of `x` to `out`, adding one.
// CUDA:
//   for (unsigned j = 0; j < w; ++j) out[threadIdx.x * w + j] = x[threadIdx.x * w + j] + 1;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn bump_rows(w: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() * w <= x.len(),
        block_dim() * w <= out.len(),
        block_dim() * w <= u32::MAX,
{
    for j in 0..w {
        proof {
            assert(thread_idx() * w + w <= block_dim() * w) by (nonlinear_arith)
                requires
                    thread_idx() < block_dim(),
            ;
        }
        out[thread_idx() * w + j] = x[thread_idx() * w + j].wrapping_add(1);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(8);
    dev.upload(&x, 6, 40);
    bump_rows::launch(&mut dev, 1, 2, 4, &x, &out);
    assert(bump_rows::out_cell(0, 1, 2));  // thread 1, iteration 2: out[1 * 4 + 2]
    let a = dev.download(&out, 6);
    assert(a == 41);
}

} // verus!
