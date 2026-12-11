// tensor/staged.rs in which only the threads below 16 stage a register. Lane 20 then loads
// from a cell of `sq` that no thread stored to, and what the multiply-accumulate computes
// from it is not what the kernel says: the kernel takes the cell to hold what thread 11
// stored, and thread 11 does not execute the store. Rejected at the instruction.
// PTX: st.shared under a condition, bar.sync, ld.shared, mma.sync. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn staged(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(32);
    let m = 31 - thread_idx();
    if thread_idx() < 16 {
        sq[thread_idx()] = q[(m / 4) * 8 + m % 4];
    }
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [sq[31 - thread_idx()], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);  //~ ERROR[msg:that there is such a thread and that it executes that store could not be shown]
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

} // verus!
