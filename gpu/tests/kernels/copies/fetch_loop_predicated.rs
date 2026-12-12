// The fetch loop with a copy that is not issued for a row beyond the sequence (the kernel
// this port aims at fetches its keys so): the copy is under a condition inside the loop.
// A row that was not fetched holds nothing the host may count on, so the kernel reads a
// staged cell only where the row was fetched.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        block_dim() <= out.len(),
        4 * rows <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        if g < rows {
            cp_async16(&s[4 * g], &x[4 * g]);
        }
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    if thread_idx() + 1 < block_dim() && 2 * thread_idx() + 3 < rows {
        out[thread_idx()] = s[8 * (thread_idx() + 1) + 5];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(32);
    let out = dev.alloc(4);
    dev.upload(&x, 13, 130);
    fetch::launch(&mut dev, 1, 4, &x, &out, 8);
    assert(fetch::out_cell(0, 0));
    let a = dev.download(&out, 0);
    assert(a == 130);  // out[0] == s[13] == x[13]: row 3, staged by thread 1
}

} // verus!
