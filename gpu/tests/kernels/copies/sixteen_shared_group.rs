// Two threads copy 16 bytes each onto the same four cells of the shared array: a data race
// between the two copies, whatever they carry.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= out.len(),
        4 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    cp_async16(&s[4 * (thread_idx() / 2)], &x[4 * thread_idx()]); //~ ERROR[msg:can be in flight on the same cell of `s` from two threads at the same time]
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * (thread_idx() / 2)];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(16);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out);
}

} // verus!
