// CUDA: flattened two-dimensional indexing with a symbolic stride (the shape of the
// flash-attention and solve-tri kernels). Thread t owns row t.
//   __global__ void fill_rows(int stride, int *m) {
//     for (int j = 0; j < stride; ++j) m[threadIdx.x * stride + j] = j;
//   }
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

} // verus!
