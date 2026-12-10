// An asynchronous copy of floats (copies/rotate.rs with `f32` cells). A copy moves the bits
// of a cell and no operation of the device touches them, so the cells of the shared array
// hold the floats of `x`; the product after the barrier is the device's `fmul` of what the
// right neighbour copied. No twin: the reference has no rule for cp.async.
// CUDA:
//   __shared__ float s[64];
//   cp.async  s[threadIdx.x] <- x[base + threadIdx.x];  commit;  wait 0;
//   __syncthreads();
//   out[base + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x] * a;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rotate_scaled(a: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        block_dim() <= 64,
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let s = shared_buf::<f32>(64);
    let base = block_idx() * block_dim();
    cp_async(&s[thread_idx()], &x[base + thread_idx()]);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()] * a;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 1, float_as_uint(1.5));
    dev.upload(&x, 2, float_as_uint(2.5));
    rotate_scaled::launch(&mut dev, 2, 2, 3.0, &x, &out);
    assert(rotate_scaled::out_cell(0, 0));  // block 0, thread 0: out[0]
    assert(rotate_scaled::out_cell(1, 1));  // block 1, thread 1: out[3]
    let p = uint_as_float(dev.download(&out, 0));
    let q = uint_as_float(dev.download(&out, 3));
    assert(p == fmul(1.5f32, 3.0f32));  // x[1] * a
    assert(q == fmul(2.5f32, 3.0f32));  // x[2] * a
}

} // verus!
