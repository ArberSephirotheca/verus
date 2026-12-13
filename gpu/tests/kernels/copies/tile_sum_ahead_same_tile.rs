// The kernel of tile_sum_ahead.rs with the fetch ahead taking tile t again where it
// should take tile t + 1. The kernel is free of races, and the author's invariant is the
// one of tile_sum_ahead.rs: it says the sum of the column over the tiles 0 .. t. What the
// expansion derives for the cell that a load reads is a cell of tile t - 1 of `x`, which
// is not what the invariant needs, and Verus rejects the invariant. Nothing about the
// tile is taken from what the author wrote.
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
            acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat), //~ ERROR[msg:invariant not satisfied at end of loop body]
    {
        cp_async_wait(0);  // tile t is complete
        sync_threads();
        acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
        sync_threads();  // before the tile is fetched again
        let more = t + 1 < n;
        cp_async_zfill(&s[thread_idx()], &x[if more { t * 64 + thread_idx() } else { 0 }], more);  // tile t + 1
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
