// The source of a copy of 16 bytes starts in the middle of a group of 16 bytes (the bug of a
// row offset that is not a multiple of 16 bytes). PTX: an address that is not a multiple of
// the access size is undefined behaviour. Rejected by the model at the copy.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 15,
        block_dim() <= out.len(),
        4 * block_dim() + 2 <= x.len(),
{
    let s = shared_buf(64);
    cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx() + 2]); //~ ERROR[async-align]
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(18);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out);
}

} // verus!
