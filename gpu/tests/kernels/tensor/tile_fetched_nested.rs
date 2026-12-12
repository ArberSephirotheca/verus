// tensor/tile_fetched.rs with the tile fetched by two nested loops, as the kernel this port
// aims at fetches it: each of the first eight threads fetches two rows, a loop over its rows
// around a loop over the two copies of 16 bytes of a row, and a row beyond the rows of `q`
// as zeros.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the instruction. What the product leaves in `s` is not derived: row `r` of the
// tile is what thread `r / 2` copied in iteration `r % 2` of its outer loop, and a cell is
// traced to a copy only where its iteration is a constant (`copies/fetch_loop_nested.rs`).
// The host claims nothing.
// CUDA:
//   if (threadIdx.x < 8) {
//     for (unsigned r = 0; r < 2; ++r) {
//       unsigned w = 2 * threadIdx.x + r;
//       bool in = w < rows;
//       for (unsigned h = 0; h < 2; ++h)
//         cp_async16_zfill(&sq[8 * w + 4 * h], &q[in ? 8 * w + 4 * h : 0], in);
//     }
//   }
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        rows >= 1,
        8 * rows <= q.len(),
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    if thread_idx() < 8 {
        for r in 0..2 {
            let w = 2 * thread_idx() + r;
            let inside = w < rows;
            for h in 0..2 {
                cp_async16_zfill(&sq[8 * w + 4 * h], &q[if inside { 8 * w + 4 * h } else { 0 }], inside);
            }
        }
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(72);  // nine rows of eight cells
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s, 9);
}

} // verus!
