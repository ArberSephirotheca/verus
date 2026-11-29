// Paper benchmark B7u: a warp primitive under a guard that mentions the thread index and is
// nevertheless the same in every lane of a warp (the llama.cpp "aligned early exit").
//   int i0 = blockDim.x * blockIdx.x + threadIdx.x;
//   if (i0 < n) { v = __shfl_sync(0xffffffff, v, 0); }
// with blockDim.x and n multiples of 32.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn aligned(n: u32, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        n % 32 == 0,
        32 <= out.len(),
{
    let i0 = block_dim() * block_idx() + thread_idx();
    let mut v = thread_idx();
    if i0 < n { //~ ERROR[msg:its condition depends on the thread index]
        v = shfl(v, 0);
    }
    out[thread_idx()] = v;
}

} // verus!
