// `cp_async` under a condition: only the first `n` threads of the block copy. The copy is in
// flight under the condition of its issue, and the commit and the wait are for every thread.
// CUDA:
//   __shared__ unsigned s[64];
//   if (threadIdx.x < n) cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   cp_async_wait(0);
//   __syncthreads();
//   if (threadIdx.x < n) out[threadIdx.x] = s[threadIdx.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn copy_some(x: &Buf, out: &Buf, n: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        n <= x.len(),
        n <= out.len(),
{
    let s = shared_buf(64);
    if thread_idx() < n {
        cp_async(&s[thread_idx()], &x[thread_idx()]);
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    if thread_idx() < n {
        out[thread_idx()] = s[thread_idx()];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 5);
    dev.upload(&x, 1, 6);
    dev.upload(&x, 2, 7);
    dev.upload(&x, 3, 8);
    copy_some::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(copy_some::out_cell(0, 1));  // thread 1 stores: 1 < 2
    let a = dev.download(&out, 1);
    assert(a == 6);
}

} // verus!
