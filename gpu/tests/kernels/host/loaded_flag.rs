// A kernel that uses a value it loads, launched by a host that allocated the buffer.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gated(flag: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        1 <= flag.len(),
        block_dim() <= y.len(),
{
    if flag[0] > 0 {
        sync_threads();
    }
    y[thread_idx()] = thread_idx();
}

pub fn host() {
    let mut dev = Device::new();
    let flag = dev.alloc(1);
    let y = dev.alloc(64);
    gated::launch(&mut dev, 1, 64, &flag, &y);
}

} // verus!
