// The norm of a decoder (RMSNorm): every row of 32 numbers divided by the root of its mean
// square plus a small number, times a weight. The root is the device's `sqrt.rn.f32`
// (RFC 0019), written `.sqrt()`; its result is named (`fsqrt`), like that of every other
// operation on floats. A block has one row: every thread stores the square of its number in
// a shared array and, after the barrier, adds up all 32. What the sum is after `j` squares
// is said by a loop invariant. The host learns of one cell which operations gave it, for
// what the device held before.
// CUDA:
//   __shared__ float s[32];
//   float v = x[blockIdx.x * 32 + threadIdx.x];
//   s[threadIdx.x] = v * v;
//   __syncthreads();
//   float acc = 0.0f;
//   for (unsigned j = 0; j < 32; j++) { acc = acc + s[j]; }
//   float r = sqrtf(acc / 32.0f + 1e-6f);
//   y[blockIdx.x * 32 + threadIdx.x] = v / r * w[threadIdx.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// The first `n` squares of the row that starts at cell `at`, added one after the other.
pub open spec fn squares(x: spec_fn(int) -> f32, at: int, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        fadd(squares(x, at, (n - 1) as nat), fmul(x(at + n - 1), x(at + n - 1)))
    }
}

kernel fn rms_norm(x: &Buf<f32>, w: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 64,
        grid_dim() * 32 <= x.len(),
        grid_dim() * 32 <= y.len(),
        32 <= w.len(),
{
    let s = shared_buf::<f32>(32);
    let v = x[block_idx() * 32 + thread_idx()];
    s[thread_idx()] = v * v;
    sync_threads();
    let mut acc: f32 = 0.0;
    for j in 0..32u32
        invariant
            acc == squares(|i: int| old(x)[i], (block_idx() * 32) as int, j as nat),
    {
        acc = acc + s[j];
    }
    let r = (acc / 32.0 + 0.000001).sqrt();
    y[block_idx() * 32 + thread_idx()] = v / r * w[thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let w = dev.alloc(32);
    let y = dev.alloc(64);
    let ghost before = dev;
    rms_norm::launch(&mut dev, 2, 32, &x, &w, &y);
    assert(rms_norm::y_cell(1, 3));  // block 1, thread 3
    let r = uint_as_float(dev.download(&y, 32 + 3));
    let ghost row = |i: int| f32_of_bits(before.mem(x.id(), i));
    assert(r == fmul(
        fdiv(row(35), fsqrt(fadd(fdiv(squares(row, 32, 32), 32.0f32), 0.000001f32))),
        f32_of_bits(before.mem(w.id(), 3)),
    ));
}

} // verus!
