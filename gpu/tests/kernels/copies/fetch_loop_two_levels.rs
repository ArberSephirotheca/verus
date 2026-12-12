// A tile of rows of two groups of 16 bytes. The kernel this port aims at fetches it with a
// loop over the rows around a loop over the groups; copies in two nested loops are not
// accepted yet (`fetch_loop_nested.rs`), so the two loops are written as one loop over the
// copies of the thread, with the row and the group computed from its variable.
// CUDA:
//   for (unsigned i = 0; i < 2; ++i) {                      // the rows of the thread
//     unsigned g = 2 * threadIdx.x + i;
//     bool in = g < rows;
//     for (unsigned j = 0; j < 2; ++j)                      // the groups of a row
//       cp_async16_zfill(&s[8 * g + 4 * j], &x[in ? 8 * g + 4 * j : 0], in);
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
    for k in 0..4 {
        let g = 2 * thread_idx() + k / 2;
        let inside = g < rows;
        cp_async16_zfill(&s[16 * thread_idx() + 4 * k], &x[if inside { 8 * g + 4 * (k % 2) } else { 0 }], inside);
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
