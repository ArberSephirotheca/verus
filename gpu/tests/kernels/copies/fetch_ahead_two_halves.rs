// copies/tiles.rs with a tile of rows, each thread's row fetched by a loop of 16-byte
// copies: while the block works on tile t, the copies of tile t + 1 are in flight to the
// other of two shared arrays. The copies of a loop are in flight where the loop over the
// tiles begins an iteration, and across the barrier in the middle of it; which array they
// are in flight to depends on whether the tile is an even or an odd one.
// Checked: no data race, no access to a cell of a copy in flight. What `out` holds is not
// derived, and the host claims nothing.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn ahead(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        8 <= out.len(),
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    for r in 0..2 {
        cp_async16(&s0[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for t in 0..n {
        if t + 1 < n {
            if (t + 1) % 2 == 0 {
                for r in 0..2 {
                    cp_async16(&s0[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            } else {
                for r in 0..2 {
                    cp_async16(&s1[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            }
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s0[8 * ((thread_idx() + 1) % 8) + 5]);
        } else {
            acc = acc.wrapping_add(s1[8 * ((thread_idx() + 1) % 8) + 5]);
        }
        sync_threads();
    }
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(640);
    let out = dev.alloc(8);
    ahead::launch(&mut dev, 1, 8, 10, &x, &out);
}

} // verus!
