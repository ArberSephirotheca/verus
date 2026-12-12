// tensor/tile_copied.rs without the barrier between the wait and the product. A wait
// completes the copies of the thread that waits, not those of the others: when lane 5 loads
// its register, the copy of thread 2 to that cell may still be in flight. A data race.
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
    let inside = thread_idx() / 2 < rows;
    cp_async16_zfill(&sq[4 * thread_idx()], &q[if inside { 4 * thread_idx() } else { 0 }], inside); //~ ERROR[msg:the copy at line 22 is in flight to a cell of `sq` that the load at line 27 can touch from another thread]
    cp_async_commit();
    cp_async_wait(0);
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
