// The host of bf16/packed_output.rs, claiming of the lower half of out[1] what went into the
// upper one. The launch says which float went into which half, and the model has no law by
// which two patterns would be equal: the claim is rejected.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy16(a: f32, x: &Buf<f32>, y: &Buf<f32>, out: &Buf)
    requires
        grid_dim() == 1,
        2 * block_dim() <= x.len(),
        2 * block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    let i = thread_idx();
    let lo = f_to_bf16(a * x[2 * i] + y[2 * i]);
    let hi = f_to_bf16(a * x[2 * i + 1] + y[2 * i + 1]);
    out[i] = lo | (hi << 16);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    let out = dev.alloc(2);
    dev.upload(&x, 3, float_as_uint(2.0));
    dev.upload(&y, 3, float_as_uint(4.0));
    let ghost before = dev;
    saxpy16::launch(&mut dev, 1, 2, 2.0, &x, &y, &out);
    assert(saxpy16::out_cell(0, 1));
    let w = dev.download(&out, 1);
    let ghost lower = fadd(fmul(2.0f32, f32_of_bits(before.mem(x.id(), 2))), f32_of_bits(before.mem(y.id(), 2)));
    let ghost upper = fadd(fmul(2.0f32, 2.0f32), 4.0f32);
    proof {
        lemma_bf16_is_16_bits(upper);
        lemma_half_of_pack16(bf16_of_f32(lower), bf16_of_f32(upper));
    }
    assert(half(w, 0) == bf16_of_f32(fadd(fmul(2.0f32, 2.0f32), 4.0f32)));  //~ ERROR[msg:assertion failed]
}

} // verus!
