// A tile of rows of two groups of 16 bytes, fetched as the kernel this port aims at fetches
// it: a loop over the rows of the thread around a loop over the groups of a row. The copies
// of the two loops are verified apart from what follows them: the body is cut where they are
// issued, where the wait ends them, and at the barrier. `fetch_loop_two_levels.rs` is the
// same fetch written as one loop.
// CUDA:
//   for (unsigned r = 0; r < 2; ++r) {                      // the rows of the thread
//     unsigned g = 2 * threadIdx.x + r;
//     bool in = g < rows;
//     for (unsigned c = 0; c < 2; ++c)                      // the groups of a row
//       cp_async16_zfill(&s[8 * g + 4 * c], &x[in ? 8 * g + 4 * c : 0], in);
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 4,
        block_dim() <= out.len(),
        rows >= 1,
        8 * rows <= x.len(),
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        let inside = g < rows;
        for c in 0..2 {
            cp_async16_zfill(&s[8 * g + 4 * c], &x[if inside { 8 * g + 4 * c } else { 0 }], inside);
        }
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[16 * ((thread_idx() + 1) % block_dim()) + 13];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(24);  // three rows of eight cells
    let out = dev.alloc(4);
    dev.upload(&x, 13, 130);
    fetch::launch(&mut dev, 1, 4, &x, &out, 3);
    assert(fetch::out_cell(0, 3));
    assert(fetch::out_cell(0, 0));
    let a = dev.download(&out, 3);
    let b = dev.download(&out, 0);
    assert(a == 130);  // out[3] == s[13] == x[13]: thread 0, row 1, second group, cell 1
    assert(b == 0);  // out[0] == s[29]: row 3 is beyond the three rows of x
}

} // verus!
