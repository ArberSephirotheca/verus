// A copy of 16 bytes with a source size, under a condition that the inference does not know
// (it is loaded after the thread's own store). Where the copy is does not depend on the
// condition, so the kernel is checked like every kernel with a copy. What the copy carries
// is not followed, and the launch says nothing about `out` (`gpu/x followed`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, flag: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= flag.len(),
        block_dim() <= out.len(),
        4 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    flag[thread_idx()] = thread_idx() % 2;
    let take = flag[thread_idx()] == 1;
    cp_async16_zfill(&s[4 * thread_idx()], &x[4 * thread_idx()], take);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(16);
    let flag = dev.alloc(4);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &flag, &out);
}

} // verus!
