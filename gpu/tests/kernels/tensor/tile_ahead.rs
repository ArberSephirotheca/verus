// tensor/tile_rounds.rs with the fetch running ahead of the products, as the loop over
// the tiles of the attention kernel this port aims at has it: per round a tile of keys and
// a tile of values, each fetched by a loop of 16-byte copies and each an operand of a
// product. While the warp multiplies the keys of tile r its values are still in flight,
// and while it multiplies the values the keys of tile r + 1 are; the values of a tile
// beyond the last are zeros.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes each instruction. What the rounds leave in `s` and `o` is not derived (a tile
// is fetched in the round before the one that multiplies it, and a word of a product is
// followed back to a copy of its own round only), and the host claims nothing.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, v: &Buf, c: &Buf<f32>, s: &Buf<f32>, o: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        q.len() == 64,
        256 * (tiles + 1) <= k.len(),
        256 * (tiles + 1) <= v.len(),
        c.len() == 128,
        s.len() == 128,
        o.len() == 128,
{
    let sk = shared_buf(256);
    let sv = shared_buf(256);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [q[g * 8 + t], q[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let mut out = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for j in 0..2 {
        cp_async16(&sk[8 * thread_idx() + 4 * j], &k[8 * thread_idx() + 4 * j]);
    }
    cp_async_commit();
    for j in 0..2 {
        cp_async16_zfill(&sv[8 * thread_idx() + 4 * j], &v[8 * thread_idx() + 4 * j], true);
    }
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(1);
        sync_threads();
        let a = [sk[g * 8 + t], sk[(g + 8) * 8 + t], sk[g * 8 + t + 4], sk[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        sync_threads();
        for j in 0..2 {
            cp_async16(&sk[8 * thread_idx() + 4 * j], &k[256 * (r + 1) + 8 * thread_idx() + 4 * j]);
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        let w = [sv[g * 8 + t], sv[(g + 8) * 8 + t], sv[g * 8 + t + 4], sv[(g + 8) * 8 + t + 4]];
        out = mma_bf16(out, w, b);
        sync_threads();
        for j in 0..2 {
            cp_async16_zfill(&sv[8 * thread_idx() + 4 * j], &v[256 * (r + 1) + 8 * thread_idx() + 4 * j], r + 1 < tiles);
        }
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
    o[g * 8 + 2 * t] = out[0];
    o[g * 8 + 2 * t + 1] = out[1];
    o[(g + 8) * 8 + 2 * t] = out[2];
    o[(g + 8) * 8 + 2 * t + 1] = out[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(64);
    let k = dev.alloc(768);
    let v = dev.alloc(768);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let o = dev.alloc(128);
    attend::launch(&mut dev, 1, 32, &q, &k, &v, &c, &s, &o, 2);
}

} // verus!
