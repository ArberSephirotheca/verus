// Two launches, the second on what the first left. The host knows the result in terms of
// what it uploaded: the first launch says what `out` holds and that `x` is as it was, and
// the second starts from that.
// CUDA:
//   rotate:  __shared__ unsigned s[64]; unsigned base = blockIdx.x * blockDim.x;
//            s[threadIdx.x] = x[base + threadIdx.x]; __syncthreads();
//            out[base + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
//   add:     unsigned i = blockIdx.x * blockDim.x + threadIdx.x; y[i] = y[i] + x[i];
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

kernel fn add(x: &Buf, y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    y[i] = y[i].wrapping_add(x[i]);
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
    assert(rotate::out_cell(0, 0));  // out[0] == x[1]
    add::launch(&mut dev, 2, 2, &x, &out);
    assert(add::y_cell(0, 0));  // out[0] == x[1] + x[0]
    let a = dev.download(&out, 0);
    assert(a == 21);
}

} // verus!
