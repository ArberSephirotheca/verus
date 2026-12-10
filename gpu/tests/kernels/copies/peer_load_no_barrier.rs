// The kernel of rotate.rs without its barrier: a thread loads the cell that another thread's
// copy is in flight to, in the block phase of the copy. A data race, reported as one, with
// the copy named.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rotate(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(64);
    cp_async(&s[thread_idx()], &x[thread_idx()]); //~ ERROR[msg:the copy at line 17 is in flight to a cell of `s` that the load at line 20 can touch from another thread]
    cp_async_commit();
    cp_async_wait(0);
    out[thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(8);
    rotate::launch(&mut dev, 1, 8, &x, &out);
}

} // verus!
