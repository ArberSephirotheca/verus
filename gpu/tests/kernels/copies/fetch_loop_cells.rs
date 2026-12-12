// Copies of four bytes in a loop: every thread stages its four cells of `x`, one copy per
// iteration, then one commit and one wait. The host learns a cell that another thread staged
// in its last iteration.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn cells(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= out.len(),
        4 * block_dim() <= x.len(),
{
    let s = shared_buf(64);
    for j in 0..4 {
        cp_async(&s[4 * thread_idx() + j], &x[4 * thread_idx() + j]);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 3];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(16);
    let out = dev.alloc(4);
    dev.upload(&x, 7, 77);
    cells::launch(&mut dev, 1, 4, &x, &out);
    assert(cells::out_cell(0, 0));
    let a = dev.download(&out, 0);
    assert(a == 77);  // out[0] == s[7] == x[7]: thread 1, iteration 3
}

} // verus!
