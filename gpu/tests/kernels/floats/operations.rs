// Every operation on floats that the model names, in Rust's spelling: `-`, `exp2`, `log2`,
// `+=`, `/`, `max`, a literal and a negative literal, a local with and without its type. The
// expansion rewrites each to the model's function (`f_sub`, `f_exp2`, ...); the host is told
// the result by the model's names, in the order in which the kernel applied them.
// CUDA:
//   float v = exp2f(x[threadIdx.x] - a);
//   v += log2f(y[threadIdx.x]);
//   float half = v / 2.0f;
//   out[threadIdx.x] = fmaxf(half, -1.0f);
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn operations(a: f32, x: &Buf<f32>, y: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    let mut v: f32 = (x[thread_idx()] - a).exp2();
    v += y[thread_idx()].log2();
    let half = v / 2.0;
    out[thread_idx()] = half.max(-1.0);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    let out = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(3.0));
    dev.upload(&y, 1, float_as_uint(8.0));
    operations::launch(&mut dev, 1, 2, 1.0, &x, &y, &out);
    assert(operations::out_cell(0, 1));
    let r = uint_as_float(dev.download(&out, 1));
    assert(r == fmax(fdiv(fadd(fexp2(fsub(3.0f32, 1.0f32)), flog2(8.0f32)), 2.0f32), -1.0f32));
}

} // verus!
