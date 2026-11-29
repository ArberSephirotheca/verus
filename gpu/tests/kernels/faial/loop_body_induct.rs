// After examples/drf/drf-loop-body-induct.cu of faial-subgroup:
//   __shared__ float buf[1024];
//   int base = threadIdx.x;
//   for (int t = 0; t < T; t++) { buf[base] = 1.0f; base += blockDim.x; }
// The index is a variable that the loop body advances by the block size.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(rounds: u32)
    requires
        grid_dim() == 1,
        rounds * block_dim() + block_dim() <= 1024,
{
    let buf = shared_buf(1024);
    let mut base = thread_idx();
    for t in 0..rounds {
        proof {
            // the index is in bounds: a fact about products
            assert(t * block_dim() + block_dim() <= rounds * block_dim()) by (nonlinear_arith)
                requires
                    t < rounds,
            ;
        }
        buf[base] = thread_idx();
        base += block_dim();
    }
}

} // verus!
