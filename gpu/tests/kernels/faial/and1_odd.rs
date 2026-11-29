// After examples/drf/drf-and1-odd.cu of faial-subgroup (--blockDim=3):
//   int i = threadIdx.x;
//   if (i & 1) y[0] = i;
// With three threads only thread 1 is odd.
//@ oracle: --block-dim=3
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 3,
        1 <= y.len(),
{
    let i = thread_idx();
    if i & 1 != 0 {
        y[0] = i;
    }
}

} // verus!
