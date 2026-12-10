// The kernel of rotate.rs without its wait: the thread ends with a copy in flight. The model
// rejects it; the kernel syntax has no check of its own for it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn no_wait(x: &Buf) //~ ERROR[async-awaited]
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
{
    let s = shared_buf(64);
    cp_async(&s[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    no_wait::launch(&mut dev, 1, 8, &x);
}

} // verus!
