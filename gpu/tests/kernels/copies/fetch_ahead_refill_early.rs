// The kernel of fetch_ahead.rs with the keys of tile t + 1 fetched one barrier too early:
// the copies are issued in the block phase in which other threads still load the keys of
// tile t from the same cells. A data race between a copy in flight and a load.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn kv(n: u32, k: &Buf, v: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        (n + 1) * 64 <= k.len(),
        (n + 1) * 64 <= v.len(),
        8 <= out.len(),
{
    let sk = shared_buf(64);
    let sv = shared_buf(64);
    let mut acc = 0u32;
    for r in 0..2 {
        cp_async16(&sk[8 * thread_idx() + 4 * r], &k[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for r in 0..2 {
        cp_async16(&sv[8 * thread_idx() + 4 * r], &v[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for t in 0..n {
        cp_async_wait(1);
        sync_threads();
        acc = acc.wrapping_add(sk[8 * ((thread_idx() + 1) % 8) + 5]);
        for r in 0..2 {
            cp_async16(&sk[8 * thread_idx() + 4 * r], &k[(t + 1) * 64 + 8 * thread_idx() + 4 * r]); //~ ERROR[msg:the copy at line 35 is in flight to a cell of `sk` that the load at line 33 can touch from another thread]
        }
        sync_threads();
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        acc = acc.wrapping_add(sv[8 * ((thread_idx() + 1) % 8) + 5]);
        sync_threads();
        for r in 0..2 {
            cp_async16(&sv[8 * thread_idx() + 4 * r], &v[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
        }
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = acc;
}

} // verus!
