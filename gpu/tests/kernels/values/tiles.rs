// A value kept in a local across barriers. Every round loads a tile of
// 64 cells into a shared array; after the barrier every thread adds the cell of its right
// neighbour to a local. What the local holds at the head of a round is not an expression of
// the loads of that round: the author says it in a loop invariant `acc == e`, which Verus
// checks like any other and from which the inference takes the value of the store after the
// loop. The host learns the sum of one column.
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
            acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
    {
        s[thread_idx()] = x[t * 64 + thread_idx()];
        sync_threads();
        acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    dev.upload(&x, 4, 10);
    dev.upload(&x, 68, 20);
    tiles::launch(&mut dev, 1, 64, 2, &x, &out);
    assert(tiles::out_cell(0, 3));  // block 0, thread 3: column 4 of both tiles
    proof {
        reveal_with_fuel(partial, 3);
    }
    let a = dev.download(&out, 3);
    assert(a == 30);
}

} // verus!
