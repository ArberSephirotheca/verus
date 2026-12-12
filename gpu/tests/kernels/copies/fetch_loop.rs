// A tile fetch with its loop (RFC 0014): every thread stages two rows of `x`, 16 bytes each,
// and a row beyond the `rows` rows of `x` is filled with zeros. One commit and one wait
// after the loop, then the barrier, then a thread reads a cell that another thread staged.
// CUDA:
//   __shared__ alignas(16) unsigned s[64];
//   for (unsigned r = 0; r < 2; ++r) {
//     unsigned g = 2 * threadIdx.x + r;                     // the row
//     bool in = g < rows;
//     // cp.async.cg.shared.global [s + 4g], [x + (in ? 4g : 0)], 16, (in ? 16 : 0)
//     cp_async16_zfill(&s[4 * g], &x[in ? 4 * g : 0], in);
//   }
//   cp_async_commit();
//   cp_async_wait<0>();
//   __syncthreads();
//   out[threadIdx.x] = s[8 * ((threadIdx.x + 1) % blockDim.x) + 5];
// The author writes no invariant. The host runs four threads on three rows and learns of
// three cells of `out` whether each holds a cell of `x` or zero.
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
    let x = dev.alloc(12);  // three rows
    let out = dev.alloc(4);
    dev.upload(&x, 1, 10);
    dev.upload(&x, 5, 50);
    dev.upload(&x, 9, 90);
    fetch::launch(&mut dev, 1, 4, &x, &out, 3);
    assert(fetch::out_cell(0, 0));
    assert(fetch::out_cell(0, 1));
    assert(fetch::out_cell(0, 3));
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 1);
    let c = dev.download(&out, 3);
    assert(a == 0);  // out[0] == s[13]: row 3 is beyond the three rows of x
    assert(b == 0);  // out[1] == s[21]: row 5
    assert(c == 50);  // out[3] == s[5] == x[5]: row 1, staged by thread 0 in its second round
}

} // verus!
