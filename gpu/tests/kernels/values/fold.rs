// A value added up in a loop without barriers. Every thread stores its input plus one to a
// shared array; after the barrier every thread adds up the whole array in a local. The loop
// invariant `acc == e` says what the local holds after `j` cells, in terms of the input
// before the launch; the inference takes the value of the store after the loop from it, and
// the host learns the sum.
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
            acc == psum(|i: int| wadd(old(x)[i], 1), j as nat),
    {
        acc = acc.wrapping_add(s[j]);
    }
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    fold::launch(&mut dev, 1, 4, &x, &out);
    assert(fold::out_cell(0, 2));  // block 0, thread 2
    proof {
        reveal_with_fuel(psum, 5);
    }
    let a = dev.download(&out, 2);
    assert(a == 14);
}

} // verus!
