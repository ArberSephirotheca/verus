// The fetch loop over a paged cache (RFCs 0013 and 0014): row g of the tile is in page
// `pt[g]` of `x`. That the copies stay inside `x` is a clause of the contract about what
// the table holds. The host puts row 1 in page 2 and row 3 in page 1, and learns of two
// cells of the tile which cell of which page each holds.
// CUDA:
//   for (unsigned r = 0; r < 2; ++r) {
//     unsigned g = 2 * threadIdx.x + r;
//     cp_async16(&s[4 * g], &x[4 * pt[g]]);
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(pt: &Buf, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 2,
        block_dim() <= out.len(),
        pt.len() == 4,  // row g of the tile is in page pt[g]
        x.len() == 12,  // three pages of four cells
        forall|g: int| 0 <= g < 4 ==> pt[g] < 3,
{
    let s = shared_buf(64);
    for r in 0..2 {
        let g = 2 * thread_idx() + r;
        cp_async16(&s[4 * g], &x[4 * pt[g]]);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
}

pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(4);
    let x = dev.alloc(12);
    let out = dev.alloc(2);
    dev.upload(&pt, 0, 1);
    dev.upload(&pt, 1, 2);
    dev.upload(&pt, 2, 0);
    dev.upload(&pt, 3, 1);
    dev.upload(&x, 5, 50);
    dev.upload(&x, 9, 90);
    fetch::launch(&mut dev, 1, 2, &pt, &x, &out);
    assert(fetch::out_cell(0, 0));
    assert(fetch::out_cell(0, 1));
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 1);
    assert(a == 50);  // out[0] == s[13]: row 3, cell 1, of page 1: x[5]
    assert(b == 90);  // out[1] == s[5]: row 1, cell 1, of page 2: x[9]
}

} // verus!
