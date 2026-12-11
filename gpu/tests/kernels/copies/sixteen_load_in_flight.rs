// The thread loads one of the four cells of its own copy of 16 bytes before it has waited
// for the copy. Rejected by the model at the load.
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
    cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]);
    cp_async_commit();
    let v = s[4 * thread_idx() + 2]; //~ ERROR[async-in-flight]
    cp_async_wait(0);
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(16);
    let out = dev.alloc(4);
    k::launch(&mut dev, 1, 4, &x, &out);
}

} // verus!
