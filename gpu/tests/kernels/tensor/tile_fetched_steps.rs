// The product in two steps of tensor/tile_copied_steps.rs, on a tile that every thread
// fetches with a loop of two copies of 16 bytes instead of two copies written out.
// The kernel is checked: no data race, no load from a cell with a copy in flight, complete
// warps. What its registers hold is not derived. A register here is loaded from a cell that
// moves with the step, and the cell was staged by a copy in a loop: the proof that states
// both verifies with too little to spare (RFC 0014), so the kernel inference does not state
// it. Either alone is followed: tensor/tile_copied_steps.rs, tensor/tile_fetched.rs.
// PTX: cp.async.cg.shared.global with a source size, cp.async.commit_group,
// cp.async.wait_group 0, bar.sync, ld.shared, mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, kt: &Buf, s: &Buf<f32>, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        rows >= 1,
        16 * rows <= q.len(),
        kt.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(256);
    let inside = thread_idx() / 2 < rows;
    for h in 0..2 {
        cp_async16_zfill(&sq[8 * thread_idx() + 4 * h], &q[if inside { 8 * thread_idx() + 4 * h } else { 0 }], inside);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut d = [0.0; 4];
    for i in 0..2 {
        let a = [
            sq[g * 16 + i * 8 + t],
            sq[(g + 8) * 16 + i * 8 + t],
            sq[g * 16 + i * 8 + t + 4],
            sq[(g + 8) * 16 + i * 8 + t + 4],
        ];
        let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
        d = mma_bf16(d, a, b);
    }
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(144);  // nine rows of sixteen cells
    let kt = dev.alloc(128);
    let s = dev.alloc(128);
    tile::launch(&mut dev, 1, 32, &q, &kt, &s, 9);
}

} // verus!
