// Rows of a stride that is loaded from memory. Thread t owns row t.
// CUDA:
//   unsigned stride = w[0];
//   if (stride <= 64) for (unsigned j = 0; j < stride; ++j) m[threadIdx.x * stride + j] = j;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill_rows(w: &Buf, m: &Buf)
    requires
        grid_dim() == 1,
        1 <= w.len(),
        block_dim() * 64 <= m.len(),
{
    let stride = w[0];
    if stride <= 64 {
        for j in 0..stride {
            proof {
                // the index is in bounds and does not overflow: a fact about products
                assert(thread_idx() * stride + stride <= block_dim() * 64) by (nonlinear_arith)
                    requires
                        thread_idx() < block_dim(),
                        stride <= 64,
                ;
            }
            m[thread_idx() * stride + j] = j;
        }
    }
}

} // verus!
