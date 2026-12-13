// What a loop over tiles computes when the tile is staged by asynchronous copies: the sum
// of one column of the input. Every iteration issues the copies of its tile, commits them
// and waits for them; after the barrier each thread adds the cell that its right neighbour
// staged.
// The author writes one invariant, about the local `acc`. Nothing is written about the
// tile: what a cell of `s` holds at the load is derived. A copy is the store of the thread
// that issued it, in the block phase of the wait that completes it; at the load the
// expansion finds the one copy that can have filled the cell in the phase before (which
// thread, which iteration), shows that no other store is in that phase, and takes the
// value the copy carried, a cell of `x` as it was before the launch.
// Checked: no data race, no access to a cell of a copy in flight; `out` holds the sums,
// and the host learns a number.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned acc = 0;
//   for (unsigned t = 0; t < n; ++t) {
//     cp_async(&s[threadIdx.x], &x[t * 64 + threadIdx.x]);
//     cp_async_commit();
//     cp_async_wait<0>();
//     __syncthreads();
//     acc += s[(threadIdx.x + 1) % 64];
//     __syncthreads();                          // before the tile is fetched again
//   }
//   out[threadIdx.x] = acc;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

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
        cp_async(&s[thread_idx()], &x[t * 64 + thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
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
    assert(tiles::out_cell(0, 3));
    proof {
        reveal_with_fuel(partial, 3);
    }
    let a = dev.download(&out, 3);
    assert(a == 30);
}

} // verus!
