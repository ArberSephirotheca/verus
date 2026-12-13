// A tile staged by copies of 16 bytes that take all of their source, and one product on
// it: tensor/tile_copied.rs without the zero fill. The copies of the threads lie side by
// side, and so do their sources: the kernel has one lemma about any cell of the tile, cell
// `i` holds cell `i` of `q` once the barrier is passed, and the instruction uses it at the
// cell of each of its four registers of A. The copy is in no loop, and the lemma has no
// iteration (RFC 0015, stage 2).
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the instruction; `s` holds the product on the tile.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        128 <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    tile::launch(&mut dev, 1, 32, &q, &k, &c, &s);
}

} // verus!
