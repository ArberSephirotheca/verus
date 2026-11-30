// After examples/drf/drf-read-congruence.cu of faial-subgroup (--block-dim=32):
//   int t = threadIdx.x;
//   int base = A[t / 32];
//   out[base + t] = t;
// With one warp per block all threads load the same cell, so the same base: the kernel never
// stores to `a`, so the value loaded from a cell is the same for every thread that loads it.
//@ oracle: --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(a: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        1 <= a.len(),
        1032 <= out.len(),
{
    let t = thread_idx();
    let base = a[t / 32];
    if base < 1000 {
        out[base + t] = t;
    }
}

} // verus!
