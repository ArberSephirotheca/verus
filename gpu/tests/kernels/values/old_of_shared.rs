// The kernel of fold.rs with an invariant that asks for a cell of the shared array before
// the launch. A shared array has no value then, and a buffer the kernel stores to is not
// what every thread loads: `old(buf)[i]` in the body is for a buffer argument that the kernel
// never stores to. The expansion says so, and names `entry(buf)[i]`.
// CUDA:
//   __shared__ unsigned s[4];
//   s[threadIdx.x] = x[threadIdx.x] + 1;
//   __syncthreads();
//   unsigned acc = 0;
//   for (unsigned j = 0; j < 4; j++) { acc = acc + s[j]; }
//   out[threadIdx.x] = acc;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

/// The sum of the first `n` values of `x`.
pub open spec fn psum(x: spec_fn(int) -> u32, n: nat) -> u32
    decreases n,
{
    if n == 0 {
        0
    } else {
        wadd(psum(x, (n - 1) as nat), x(n - 1))
    }
}

kernel fn fold(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= x.len(),
        4 <= out.len(),
{
    let s = shared_buf(4);
    s[thread_idx()] = x[thread_idx()].wrapping_add(1);
    sync_threads();
    let mut acc: u32 = 0;
    for j in 0..4u32
        invariant
            acc == psum(|i: int| old(s)[i], j as nat), //~ ERROR[msg:is a cell of a buffer argument that the kernel never stores to, as it was before the launch]
    {
        acc = acc.wrapping_add(s[j]);
    }
    out[thread_idx()] = acc;
}

} // verus!
