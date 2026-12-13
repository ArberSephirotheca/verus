// A row of 32 cells staged in every round by copies of one cell, one for each thread, and a
// product on it: the copies lie side by side as the copies of 16 bytes of
// tensor/tile_rounds.rs do, and the kernel's lemma about a cell of what they stage has no
// cases: cell `i` is the copy of thread `i`, and holds cell `32 * r + i` of `q` once the
// first barrier of round `r` is passed. A lane takes its four registers of A from cells
// `g`, `g + 8`, `g + 16` and `g + 24`, with `g = thread_idx() / 4` (RFC 0015, stage 2).
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the instruction; `s` holds what the rounds accumulated.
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
        32 * tiles <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(32);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for r in 0..tiles {
        cp_async(&sq[thread_idx()], &q[32 * r + thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g], sq[g + 8], sq[g + 16], sq[g + 24]];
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
    let q = dev.alloc(64);
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
}

} // verus!
