// tensor/tile_rounds_offset.rs in a shared array of 512 cells, with the second register of
// a lane loaded from cell `(g + 8) * 8 + t + 256`: a cell beyond the 128 that the copies
// of the 32 threads stage, which no thread of the block stores to. The kernel takes the
// register to hold what a copy carried, by its lemma about a cell of the tile, and that
// lemma asks for a cell of the tile. Rejected at the load.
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
    let sq = shared_buf(512);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for r in 0..tiles {
        cp_async16(&sq[4 * thread_idx() + 128], &q[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t + 128], sq[(g + 8) * 8 + t + 256], sq[g * 8 + t + 132], sq[(g + 8) * 8 + t + 132]];  //~ ERROR[msg:that the cell is one of those that the copies of the threads of the block stage could not be shown]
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
