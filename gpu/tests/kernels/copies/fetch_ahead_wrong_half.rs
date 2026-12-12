// The kernel of fetch_ahead_two_halves.rs with the two shared arrays mixed up at the load:
// while tile t + 1 is in flight to one array, the thread loads a cell of its own row of
// that array. Rejected by the model at each of the two loads.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn ahead(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        8 <= out.len(),
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    for r in 0..2 {
        cp_async16(&s0[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for t in 0..n {
        if t + 1 < n {
            if (t + 1) % 2 == 0 {
                for r in 0..2 {
                    cp_async16(&s0[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            } else {
                for r in 0..2 {
                    cp_async16(&s1[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            }
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s1[8 * thread_idx() + 5]); //~ ERROR[async-in-flight]
        } else {
            acc = acc.wrapping_add(s0[8 * thread_idx() + 5]); //~ ERROR[async-in-flight]
        }
        sync_threads();
    }
    out[thread_idx()] = acc;
}

} // verus!
