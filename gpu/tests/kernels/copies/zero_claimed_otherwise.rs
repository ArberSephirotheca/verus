// zero_fill.rs with a host that takes the cell of a thread beyond `n` for the cell of `x`
// that the thread named: the copy took nothing, and the cell holds zero.
// CUDA:
//   __shared__ unsigned s[64];
//   bool in = threadIdx.x < n;
//   // cp.async.ca.shared.global [s + t], [x + (in ? t : 0)], 4, (in ? 4 : 0)
//   cp_async_zfill(&s[threadIdx.x], &x[in ? threadIdx.x : 0], in);
//   cp_async_commit();
//   cp_async_wait(0);
//   __syncthreads();
//   out[threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rotate_fill(x: &Buf, out: &Buf, n: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= out.len(),
        n >= 1,
        n <= x.len(),
{
    let s = shared_buf(64);
    let inside = thread_idx() < n;
    cp_async_zfill(&s[thread_idx()], &x[if inside { thread_idx() } else { 0 }], inside);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&out, 1, 99);
    rotate_fill::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(rotate_fill::out_cell(0, 0));
    assert(rotate_fill::out_cell(0, 1));
    assert(rotate_fill::out_cell(0, 3));
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 1);
    let c = dev.download(&out, 3);
    assert(a == 11);  // out[0] == s[1] == x[1]
    assert(b == 10);  //~ ERROR[msg:assertion failed]
    assert(c == 10);  // out[3] == s[0] == x[0]
}

} // verus!
