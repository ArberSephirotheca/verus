// The kernel of tiles.rs without the barrier at the end of an iteration: the copy of tile
// t + 2 is issued to a half of the shared memory in the block phase in which other threads
// still load tile t from it. A data race between a copy in flight and a load.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tiles(n: u32, x: &Buf, out: &Buf)
    requires
        block_dim() == 64,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        grid_dim() * 64 <= out.len(),
        grid_dim() * 64 <= u32::MAX,
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    cp_async(&s0[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
    for t in 0..n {
        if t + 1 < n {
            if (t + 1) % 2 == 0 {
                cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]); //~ ERROR[msg:the copy at line 26 is in flight to a cell of `s0` that the load at line 35 can touch from another thread]
            } else {
                cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]); //~ ERROR[msg:the copy at line 28 is in flight to a cell of `s1` that the load at line 37 can touch from another thread]
            }
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s0[(thread_idx() + 1) % 64]);
        } else {
            acc = acc.wrapping_add(s1[(thread_idx() + 1) % 64]);
        }
    }
    out[block_idx() * 64 + thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(640);
    let out = dev.alloc(128);
    tiles::launch(&mut dev, 2, 64, 10, &x, &out);
}

} // verus!
