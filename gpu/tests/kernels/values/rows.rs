// A store in a loop: every thread fills its row, one cell per iteration. The host knows every
// cell, by block, thread and iteration.
// CUDA:
//   for (unsigned j = 0; j < stride; ++j) m[threadIdx.x * stride + j] = j;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill_rows(stride: u32, m: &Buf)
    requires
        grid_dim() == 1,
        block_dim() * stride <= m.len(),
        block_dim() * stride <= u32::MAX,
{
    for j in 0..stride {
        proof {
            // the index is in bounds and does not overflow: a fact about products
            assert(thread_idx() * stride + stride <= block_dim() * stride) by (nonlinear_arith)
                requires
                    thread_idx() < block_dim(),
            ;
        }
        m[thread_idx() * stride + j] = j;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let m = dev.alloc(64);
    fill_rows::launch(&mut dev, 1, 8, 8, &m);
    assert(fill_rows::m_cell(0, 3, 5));  // block 0, thread 3, iteration 5: m[3 * 8 + 5]
    let a = dev.download(&m, 29);
    assert(a == 5);
}

} // verus!
