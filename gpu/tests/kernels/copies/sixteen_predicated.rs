// A copy of 16 bytes under a condition (a predicated instruction): the threads beyond `rows`
// issue no copy, and nothing is known of their cells of the tile. The commit and the wait
// are for every thread.
// CUDA:
//   __shared__ alignas(16) unsigned s[64];
//   if (threadIdx.x < rows) cp_async16(&s[4 * threadIdx.x], &x[4 * threadIdx.x]);
//   cp_async_commit();
//   cp_async_wait(0);
//   __syncthreads();
//   if (threadIdx.x < rows) out[threadIdx.x] = s[4 * threadIdx.x + 3];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch_some(x: &Buf, out: &Buf, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        rows <= block_dim(),
        rows <= out.len(),
        4 * rows <= x.len(),
{
    let s = shared_buf(64);
    if thread_idx() < rows {
        cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    if thread_idx() < rows {
        out[thread_idx()] = s[4 * thread_idx() + 3];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    dev.upload(&x, 3, 13);
    dev.upload(&x, 7, 17);
    fetch_some::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(fetch_some::out_cell(0, 1));  // thread 1 stores: 1 < 2
    let a = dev.download(&out, 1);
    assert(a == 17);  // out[1] == s[7] == x[7]
}

} // verus!
