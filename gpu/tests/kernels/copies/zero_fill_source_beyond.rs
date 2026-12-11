// zero_fill.rs with the index of the source not kept inside `x`: a thread beyond `n` gives the
// source size 0 and an address past the end of the buffer. PTX does not say that the device
// does not access the address, so a copy that takes nothing still names a cell of its source.
// Rejected by the model at the copy.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, out: &Buf, n: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= out.len(),
        n <= x.len(),
{
    let s = shared_buf(64);
    cp_async_zfill(&s[thread_idx()], &x[thread_idx()], thread_idx() < n); //~ ERROR[bounds]
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out, 2);
}

} // verus!
