// The fetch loop of `fetch_loop.rs` with a host that claims another value for a cell that
// thread 0 staged in its second round. Rejected at the claim.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        block_dim() <= out.len(),
        rows >= 1,
        4 * rows <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        let inside = g < rows;
        cp_async16_zfill(&s[4 * g], &x[if inside { 4 * g } else { 0 }], inside);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(12);
    let out = dev.alloc(4);
    dev.upload(&x, 5, 50);
    fetch::launch(&mut dev, 1, 4, &x, &out, 3);
    assert(fetch::out_cell(0, 3));
    let c = dev.download(&out, 3);
    assert(c == 51); //~ ERROR[msg:assertion failed]
}

} // verus!
