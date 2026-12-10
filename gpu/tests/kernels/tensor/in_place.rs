// `s += q * kt`: the tile of C is loaded from the buffer that the result is stored to. Every
// lane loads and stores its own four cells, so there is no race, and the kernel is checked
// for that and for the participation of every lane. What the result is in terms of the
// device before is not followed yet (`gpu/x followed`: `store-value`): a lane cannot state
// what another lane loaded from a buffer the kernel stores to (stage 2 of gpu/rfcs/0012).
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn accumulate(q: &Buf, kt: &Buf, s: &Buf<f32>)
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
    let acc = [s[g * 8 + 2 * t], s[g * 8 + 2 * t + 1], s[(g + 8) * 8 + 2 * t], s[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

} // verus!
