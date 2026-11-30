// A warp collective under a condition loaded from memory.
// CUDA:
//   unsigned v = x[threadIdx.x];
//   if (mode[threadIdx.x / 32] == 1) v += __shfl_xor_sync(0xffffffff, v, 1);
//   y[threadIdx.x] = v;
// Every lane of a warp loads the same cell of mode, which the kernel never stores to, so the
// lanes of a warp take the branch the same way. (Two warps load two cells and may differ:
// that is fine for a warp collective.)
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gated_shuffle(mode: &Buf, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        2 <= mode.len(),
        64 <= x.len(),
        64 <= y.len(),
{
    let mut v = x[thread_idx()];
    if mode[thread_idx() / 32] == 1 {
        v = v.wrapping_add(shfl_xor(v, 1));
    }
    y[thread_idx()] = v;
}

} // verus!
