// A copy outside the loop and the copies of the loop, in flight together and in one group.
// (Two stores of a thread to `s` that are not both in the loop: the kernel is checked, and
// its values are not followed.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 4,
        block_dim() <= out.len(),
        16 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    cp_async16(&s[16 * thread_idx() + 12], &x[16 * thread_idx() + 12]);
    for r in 0..2 {
        cp_async16(&s[16 * thread_idx() + 4 * r], &x[16 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[16 * ((thread_idx() + 1) % block_dim()) + 5].wrapping_add(s[16 * thread_idx() + 13]);
}

} // verus!
