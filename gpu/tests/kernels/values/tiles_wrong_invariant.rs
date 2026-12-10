// The kernel of tiles.rs with an invariant that names the thread's own column, where the
// kernel adds up the column of its right neighbour. The invariant is an ordinary loop
// invariant: Verus checks it against what the loads return, and rejects it. Nothing is
// taken from an invariant that does not hold.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned acc = 0;
//   for (unsigned t = 0; t < n; t++) {
//     s[threadIdx.x] = x[t * 64 + threadIdx.x];
//     __syncthreads();
//     acc = acc + s[(threadIdx.x + 1) % 64];
//     __syncthreads();
//   }
//   out[threadIdx.x] = acc;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

/// The sum of cell `c` of the first `t` tiles of 64 cells.
pub open spec fn partial(x: spec_fn(int) -> u32, c: nat, t: nat) -> u32
    decreases t,
{
    if t == 0 {
        0
    } else {
        wadd(partial(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}

kernel fn tiles(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf(64);
    let mut acc: u32 = 0;
    for t in 0..n
        invariant
            acc == partial(|i: int| old(x)[i], thread_idx(), t as nat), //~ ERROR[msg:invariant not satisfied at end of loop body]
    {
        s[thread_idx()] = x[t * 64 + thread_idx()];
        sync_threads();
        acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = acc;
}

} // verus!
