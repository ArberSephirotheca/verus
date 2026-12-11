// A tile fetch without its loop: thread t stages row t of `x`, 16 bytes, with one instruction.
// A row beyond the `rows` rows of `x` is not loaded: the instruction has source size 0 and
// fills the row of the tile with zeros. The host knows which cells of the tile hold a cell
// of `x` and which hold zero.
// CUDA:
//   __shared__ alignas(16) unsigned s[64];
//   bool in = threadIdx.x < rows;
//   // cp.async.cg.shared.global [s + 4t], [x + (in ? 4t : 0)], 16, (in ? 16 : 0)
//   cp_async16_zfill(&s[4 * threadIdx.x], &x[in ? 4 * threadIdx.x : 0], in);
//   cp_async_commit();
//   cp_async_wait(0);
//   __syncthreads();
//   out[threadIdx.x] = s[4 * ((threadIdx.x + 1) % blockDim.x) + 2];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch_rows(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= out.len(),
        rows >= 1,
        4 * rows <= x.len(),
{
    let s = shared_buf(64);
    let inside = thread_idx() < rows;
    cp_async16_zfill(&s[4 * thread_idx()], &x[if inside { 4 * thread_idx() } else { 0 }], inside);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 2];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    dev.upload(&x, 2, 22);
    dev.upload(&x, 6, 26);
    dev.upload(&out, 1, 99);
    fetch_rows::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(fetch_rows::out_cell(0, 0));
    assert(fetch_rows::out_cell(0, 1));
    assert(fetch_rows::out_cell(0, 3));
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 1);
    let c = dev.download(&out, 3);
    assert(a == 26);  // out[0] == s[6] == x[6]
    assert(b == 0);  // out[1] == s[10]: row 2 is beyond the two rows of x
    assert(c == 22);  // out[3] == s[2] == x[2]
}

} // verus!
