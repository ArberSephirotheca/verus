// Every block rotates its slice of `x` into `out`, staged through a shared array. The host
// writes nothing about the kernel but the call, and knows `out` afterwards.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned base = blockIdx.x * blockDim.x;
//   s[threadIdx.x] = x[base + threadIdx.x];
//   __syncthreads();
//   out[base + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rotate(x: &Buf, out: &Buf)
    requires
        block_dim() <= 64,
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let s = shared_buf(64);
    let base = block_idx() * block_dim();
    s[thread_idx()] = x[base + thread_idx()];
    sync_threads();
    out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&x, 2, 12);
    dev.upload(&x, 3, 13);
    rotate::launch(&mut dev, 2, 2, &x, &out);
    assert(rotate::out_cell(0, 0));  // block 0, thread 0: out[0]
    assert(rotate::out_cell(1, 1));  // block 1, thread 1: out[3]
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 3);
    assert(a == 11);  // x[1]
    assert(b == 12);  // x[2]
}

} // verus!
