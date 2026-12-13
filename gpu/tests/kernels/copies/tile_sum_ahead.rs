// tile_sum.rs with the fetch one tile ahead of the work: the copies of tile t + 1 are
// issued at the end of iteration t and are in flight where the loop begins its next
// iteration; the copies of tile 0 are issued before the loop; the fetch beyond the last
// tile takes nothing and fills with zeros.
// The copy that fills the cell a load reads was issued by another iteration than the one
// that loads (or before the loop), and it is completed by the wait at the head of the
// loop. The expansion counts the block phase of a copy as the iteration that issued it
// counts it, so that "the copy of iteration t - 1" and "the copy before the loop" are two
// cases at the load, each with the value it carried. The author's invariant is the one of
// tile_sum.rs.
// Checked: no data race, no access to a cell of a copy in flight; `out` holds the sums,
// and the host learns a number.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned acc = 0;
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);                 // tile 0
//   cp_async_commit();
//   for (unsigned t = 0; t < n; ++t) {
//     cp_async_wait<0>();                                       // tile t is complete
//     __syncthreads();
//     acc += s[(threadIdx.x + 1) % 64];
//     __syncthreads();                                          // before the tile is fetched again
//     bool more = t + 1 < n;
//     cp_async_zfill(&s[threadIdx.x], &x[more ? (t + 1) * 64 + threadIdx.x : 0], more);   // tile t + 1
//     cp_async_commit();
//   }
//   cp_async_wait<0>();
//   __syncthreads();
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
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf(64);
    let mut acc: u32 = 0;
    cp_async(&s[thread_idx()], &x[thread_idx()]);  // tile 0
    cp_async_commit();
    for t in 0..n
        invariant
            acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
    {
        cp_async_wait(0);  // tile t is complete
        sync_threads();
        acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
        sync_threads();  // before the tile is fetched again
        let more = t + 1 < n;
        cp_async_zfill(&s[thread_idx()], &x[if more { (t + 1) * 64 + thread_idx() } else { 0 }], more);  // tile t + 1
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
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
