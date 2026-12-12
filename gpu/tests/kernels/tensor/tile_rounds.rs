// A tile fetched in every round of a loop with barriers, and the product on it accumulated:
// the loop over the tiles of the attention kernel this port aims at first. Each round
// issues its copies, waits for them, and passes a barrier before a lane loads from the
// tile; the second barrier ends the round before the next one overwrites the tile.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the instruction. What the rounds leave in `s` is not derived (the kernel has an
// asynchronous copy in a loop with barriers), and the host claims nothing.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        128 * tiles <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for r in 0..tiles {
        cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        sync_threads();
    }
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(256);
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
}

} // verus!
