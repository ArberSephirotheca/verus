// A value loaded before the barrier, kept in a local, and used after it together with what
// another thread stored.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned base = blockIdx.x * blockDim.x;
//   unsigned mine = x[base + threadIdx.x];
//   s[threadIdx.x] = mine;
//   __syncthreads();
//   out[base + threadIdx.x] = mine + s[(threadIdx.x + 1) % blockDim.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pair_sum(x: &Buf, out: &Buf)
    requires
        block_dim() <= 64,
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let s = shared_buf(64);
    let base = block_idx() * block_dim();
    let mine = x[base + thread_idx()];
    s[thread_idx()] = mine;
    sync_threads();
    out[base + thread_idx()] = mine.wrapping_add(s[(thread_idx() + 1) % block_dim()]);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    pair_sum::launch(&mut dev, 2, 2, &x, &out);
    assert(pair_sum::out_cell(0, 0));  // out[0] == x[0] + x[1]
    assert(pair_sum::out_cell(1, 1));  // out[3] == x[3] + x[2]
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 3);
    assert(a == 3);
    assert(b == 7);
}

} // verus!
