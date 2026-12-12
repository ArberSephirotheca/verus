// Copies of one cell in two nested loops: a loop over the rows of the thread around a loop
// over the four cells of a row.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn cells(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 4,
        block_dim() <= out.len(),
        rows >= 1,
        4 * rows <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        let inside = g < rows;
        for c in 0..4 {
            cp_async_zfill(&s[4 * g + c], &x[if inside { 4 * g + c } else { 0 }], inside);
        }
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(12);  // three rows of four cells
    let out = dev.alloc(4);
    dev.upload(&x, 5, 130);
    cells::launch(&mut dev, 1, 4, &x, &out, 3);
    assert(cells::out_cell(0, 3));
    assert(cells::out_cell(0, 0));
    let a = dev.download(&out, 3);
    let b = dev.download(&out, 0);
    assert(a == 130);  // out[3] == s[5] == x[5]: thread 0, row 1, cell 1
    assert(b == 0);  // out[0] == s[13]: row 3 is beyond the three rows of x
}

} // verus!
