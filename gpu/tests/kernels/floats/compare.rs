// A comparison of floats (`<`, the model's `f_lt`) decides which of two stores happens. The
// kernel is memory safe and race free whichever way it goes: both stores are to the thread's
// own cell. The inference knows the condition (`flt(x[t], lo)`). Which of two stores of a
// thread to one cell in one block phase leaves its value is not followed, for floats as for
// integers (`gpu/x followed`: `several-stores`), so the launch says nothing about `out`.
// (clamp.rs chooses the value first and stores once: that is followed.)
// CUDA:
//   float v = x[threadIdx.x];
//   if (v < lo) { out[threadIdx.x] = lo; } else { out[threadIdx.x] = v; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn clamp_below(lo: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let v = x[thread_idx()];
    if v < lo {
        out[thread_idx()] = lo;
    } else {
        out[thread_idx()] = v;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    clamp_below::launch(&mut dev, 1, 2, 0.0, &x, &out);
    // `x` is not stored to: it holds what it held
    let r = uint_as_float(dev.download(&x, 1));
    assert(r == 1.5f32);
}

} // verus!
