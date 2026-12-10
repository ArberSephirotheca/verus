// tensor/two_warps.rs in a block of 48 threads: the second warp has 16 lanes. The model
// allows the multiply-accumulate in a complete warp of 32 threads only (PTX: undefined "if
// any thread in the warp has exited", and the fragments are those of 32 lanes), so the
// contract has to give complete warps.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tiles(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 48,
        q.len() == 256,
        kt.len() == 128,
        c.len() == 256,
        s.len() == 256,
{
    let w = thread_idx() / 32;
    let g = thread_idx() % 32 / 4;
    let t = thread_idx() % 4;
    let a = [
        q[w * 128 + g * 8 + t],
        q[w * 128 + (g + 8) * 8 + t],
        q[w * 128 + g * 8 + t + 4],
        q[w * 128 + (g + 8) * 8 + t + 4],
    ];
    let b = [kt[w * 64 + g * 8 + t], kt[w * 64 + g * 8 + t + 4]];
    let acc = [
        c[w * 128 + g * 8 + 2 * t],
        c[w * 128 + g * 8 + 2 * t + 1],
        c[w * 128 + (g + 8) * 8 + 2 * t],
        c[w * 128 + (g + 8) * 8 + 2 * t + 1],
    ];
    let d = mma_bf16(acc, a, b);  //~ ERROR[complete-warp]
    s[w * 128 + g * 8 + 2 * t] = d[0];
    s[w * 128 + g * 8 + 2 * t + 1] = d[1];
}

} // verus!
