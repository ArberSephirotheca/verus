// The fetch loop inside a loop with barriers: every round fetches a tile, waits for it, and
// after the barrier a thread adds a cell that another thread staged. The copies of a round
// are ended in the round. (What a register accumulates over the rounds is for an `ensures`
// to say; this kernel is checked, and its value is not followed.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rounds(n: u32, x: &Buf, out: &Buf)
    requires
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        grid_dim() * 8 <= out.len(),
        grid_dim() * 8 <= u32::MAX,
{
    let s = shared_buf(64);
    let mut acc = 0u32;
    for t in 0..n {
        for r in 0..2 {
            cp_async16(&s[8 * thread_idx() + 4 * r], &x[t * 64 + 8 * thread_idx() + 4 * r]);
        }
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        acc = acc.wrapping_add(s[8 * ((thread_idx() + 1) % 8) + 5]);
        sync_threads();
    }
    out[block_idx() * 8 + thread_idx()] = acc;
}

} // verus!
