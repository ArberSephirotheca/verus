// As row_ownership, but a row is one cell longer than the stride: the last cell of row t is
// the first cell of row t + 1.
//   for (int j = 0; j <= stride; ++j) m[threadIdx.x * stride + j] = j;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill_rows(stride: u32, m: &Buf)
    requires
        grid_dim() == 1,
        block_dim() * stride + 1 <= m.len(),
        block_dim() * stride + 1 <= u32::MAX,
        stride < 1000000,
{
    for j in 0..stride + 1 {
        proof {
            assert(thread_idx() * stride + stride <= block_dim() * stride) by (nonlinear_arith)
                requires
                    thread_idx() < block_dim(),
            ;
        }
        m[thread_idx() * stride + j] = j; //~ ERROR[msg:data race: the store at line 23 and the store at line 23 can touch the same cell of `m`]
    }
}

} // verus!
