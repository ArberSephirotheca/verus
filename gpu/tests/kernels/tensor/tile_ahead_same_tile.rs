// tile_ahead_one.rs with a wrong fetch: a round issues the copies of its own tile again,
// where it is to fetch the tile of the next round, so that round `r` multiplies tile
// `r - 1` and the first round tile 0. No access of it races and every lane takes part, so
// only what `s` holds can tell. The copies before the loop and the copies of a round do
// not carry one tile for the round that loads it, the launch does not say what `s` holds,
// and what the host of tile_ahead_one.rs expects is rejected at the claim.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        128 * (tiles + 1) <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        sync_threads();
        cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);
        cp_async_commit();
    }
    cp_async_wait(0);
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(384);  // two tiles of sixteen rows, and the one that the last round fetches
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    // the product on tile 0, then the product on tile 1 accumulated on it
    assert(r == mma_bf16_elem( //~ ERROR[msg:assertion failed]
        9,
        3,
        row(qm, 128, 9),
        row(km, 0, 3),
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
    ));
}

} // verus!
