// Half of the lanes leave before the multiply-accumulate. PTX: undefined "if any thread in
// the warp has exited". An early exit is the rest of the body under its condition, which
// the lanes do not take alike.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn leavers(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    if thread_idx() >= 16 {  //~ ERROR[msg:its condition depends on the thread index]
        return;
    }
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
}

} // verus!
