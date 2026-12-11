// The destination of a copy of 16 bytes starts one cell into a group of 16 bytes of the
// shared array. Rejected by the model at the copy.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 15,
        block_dim() <= out.len(),
        4 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    cp_async16(&s[4 * thread_idx() + 1], &x[4 * thread_idx()]); //~ ERROR[async-align]
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * thread_idx() + 1];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(16);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out);
}

} // verus!
