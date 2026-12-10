// Two groups of copies, waited for one after the other: `cp_async_wait(1)` waits for every
// group but the most recent one. After it the first copy is the thread's store and the
// thread may load what it copied; the second copy is still in flight.
// CUDA:
//   __shared__ unsigned s[128];
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   cp_async(&s[64 + threadIdx.x], &y[threadIdx.x]);
//   cp_async_commit();
//   cp_async_wait(1);
//   unsigned a = s[threadIdx.x];
//   cp_async_wait(0);
//   unsigned b = s[64 + threadIdx.x];
//   out[threadIdx.x] = a + b;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn two_groups(x: &Buf, y: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(128);
    cp_async(&s[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
    cp_async(&s[64 + thread_idx()], &y[thread_idx()]);
    cp_async_commit();
    cp_async_wait(1);
    let a = s[thread_idx()];
    cp_async_wait(0);
    let b = s[64 + thread_idx()];
    out[thread_idx()] = a.wrapping_add(b);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    let out = dev.alloc(8);
    two_groups::launch(&mut dev, 1, 8, &x, &y, &out);
}

} // verus!
