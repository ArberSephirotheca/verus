// The copies of the loop are still in flight at a barrier: the wait comes after it. The
// copies are declared in the block phase after the barrier too, and they are stores of the
// phase of the wait.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        block_dim() <= out.len(),
        8 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    sync_threads();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(32);
    let out = dev.alloc(4);
    dev.upload(&x, 5, 50);
    fetch::launch(&mut dev, 1, 4, &x, &out);
    assert(fetch::out_cell(0, 3));
    let a = dev.download(&out, 3);
    assert(a == 50);  // out[3] == s[5] == x[5]
}

} // verus!
