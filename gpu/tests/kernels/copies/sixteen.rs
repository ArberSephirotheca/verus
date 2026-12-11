// A copy of 16 bytes: every thread stages four cells of `x` with one instruction, and loads
// one of the four cells that its neighbour staged.
// CUDA:
//   __shared__ alignas(16) unsigned s[64];
//   // cp.async.cg.shared.global [s + 4t], [x + 4t], 16
//   cp_async16(&s[4 * threadIdx.x], &x[4 * threadIdx.x]);
//   cp_async_commit();
//   cp_async_wait(0);
//   __syncthreads();
//   out[threadIdx.x] = s[4 * ((threadIdx.x + 1) % blockDim.x) + 1];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        4 * block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(64);
    cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 1];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(2);
    dev.upload(&x, 1, 21);
    dev.upload(&x, 5, 25);
    fetch::launch(&mut dev, 1, 2, &x, &out);
    assert(fetch::out_cell(0, 0));
    assert(fetch::out_cell(0, 1));
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 1);
    assert(a == 25);  // out[0] == s[5] == x[5]
    assert(b == 21);  // out[1] == s[1] == x[1]
}

} // verus!
