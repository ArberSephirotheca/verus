// The buffer ends inside the 16 bytes that the last thread copies: the kernel asks for two
// cells fewer than it reads. Rejected by the model at the copy.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= out.len(),
        4 * block_dim() <= x.len() + 2,
{
    let s = shared_buf(64);
    cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]); //~ ERROR[bounds]
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(14);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out);
}

} // verus!
