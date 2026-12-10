// The thread loads the destination of its own copy before it has waited for the copy: what
// the load returns depends on when the copy runs. Rejected by the model at the load.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn early_load(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(64);
    cp_async(&s[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
    let v = s[thread_idx()]; //~ ERROR[async-in-flight]
    cp_async_wait(0);
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(8);
    early_load::launch(&mut dev, 1, 8, &x, &out);
}

} // verus!
