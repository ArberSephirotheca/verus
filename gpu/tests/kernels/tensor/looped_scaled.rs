// A loop that does more to its register than accumulate: after the multiply-accumulate each
// iteration halves an element. The register is then not a function of the iteration that
// the inference finds, and the instruction is checked for safety only (every lane of the
// warp executes it in every iteration, as the warp schedule says). What is stored after
// the loop is not followed (`gpu/x followed`: `store-value`).
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 and mul.f32 in a loop. No twin,
// as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rounds(q: &Buf, kt: &Buf, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let mut d = [0.0; 4];
    for i in 0..4 {
        d = mma_bf16(d, a, b);
        d[0] = d[0] * 0.5;
    }
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

} // verus!
