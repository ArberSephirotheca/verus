// The kernels of `speed.py`, for sizes at which time can be measured. `kernels.cu` has the same
// kernels as they are written in CUDA. Safety only.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(a: f32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 256,
        grid_dim() * 256 <= x.len(),
        grid_dim() * 256 <= y.len(),
        grid_dim() * 256 <= u32::MAX,
{
    let i = block_idx() * 256 + thread_idx();
    y[i] = a * x[i] + y[i];
}

// the next thread of the block, by a remainder of a number the compiler does not know
kernel fn rotate(x: &Buf, out: &Buf)
    requires
        block_dim() == 256,
        grid_dim() * 256 <= x.len(),
        grid_dim() * 256 <= out.len(),
        grid_dim() * 256 <= u32::MAX,
{
    let i = block_idx() * 256 + thread_idx();
    out[i] = x[block_idx() * 256 + (thread_idx() + 1) % block_dim()];
}

// a round of attention over every tile, one head to a block, as tensor/head_normalised.rs
kernel fn attend(q: &Buf, kt: &Buf, vt: &Buf, o: &Buf<f32>, tiles: u32)
    requires
        grid_dim() <= 4096,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4096,
        grid_dim() * 128 <= q.len(),
        128 * tiles <= kt.len(),
        128 * tiles <= vt.len(),
        grid_dim() * 128 <= o.len(),
{
    let sk = shared_buf(128);
    let sv = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = block_idx() * 128;
    let a = [q[b + g * 8 + t], q[b + (g + 8) * 8 + t], q[b + g * 8 + t + 4], q[b + (g + 8) * 8 + t + 4]];
    let mut acc = [0.0; 4];
    let mut m0: f32 = uint_as_float(0xff80_0000);
    let mut m1: f32 = uint_as_float(0xff80_0000);
    let mut d0: f32 = 0.0;
    let mut d1: f32 = 0.0;
    for r in 0..tiles {
        cp_async16(&sk[4 * thread_idx()], &kt[128 * r + 4 * thread_idx()]);
        cp_async16(&sv[4 * thread_idx()], &vt[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let k0 = [sk[g * 8 + t], sk[g * 8 + t + 4]];
        let k1 = [sk[(g + 8) * 8 + t], sk[(g + 8) * 8 + t + 4]];
        let s0 = mma_bf16([0.0; 4], a, k0);
        let s1 = mma_bf16([0.0; 4], a, k1);
        // the maximum of each of the lane's two rows over the sixteen keys of the tile
        let mut n0 = s0[0].max(s0[1]).max(s1[0].max(s1[1]));
        let mut n1 = s0[2].max(s0[3]).max(s1[2].max(s1[3]));
        n0 = n0.max(shfl_xor(n0, 1));
        n0 = n0.max(shfl_xor(n0, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        // what was accumulated so far, rescaled to the new maximum
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
        // the sum of the weights of each row over the sixteen keys of the tile
        let mut w0 = (s0[0] - m0).exp2() + (s0[1] - m0).exp2() + (s1[0] - m0).exp2() + (s1[1] - m0).exp2();
        let mut w1 = (s0[2] - m1).exp2() + (s0[3] - m1).exp2() + (s1[2] - m1).exp2() + (s1[3] - m1).exp2();
        w0 = w0 + shfl_xor(w0, 1);
        w0 = w0 + shfl_xor(w0, 2);
        w1 = w1 + shfl_xor(w1, 1);
        w1 = w1 + shfl_xor(w1, 2);
        d0 = d0 * f0 + w0;
        d1 = d1 * f1 + w1;
        // the weights of the round, relative to the maximum
        let p = [
            f_to_bf16((s0[0] - m0).exp2()) | (f_to_bf16((s0[1] - m0).exp2()) << 16),
            f_to_bf16((s0[2] - m1).exp2()) | (f_to_bf16((s0[3] - m1).exp2()) << 16),
            f_to_bf16((s1[0] - m0).exp2()) | (f_to_bf16((s1[1] - m0).exp2()) << 16),
            f_to_bf16((s1[2] - m1).exp2()) | (f_to_bf16((s1[3] - m1).exp2()) << 16),
        ];
        let v = [sv[g * 8 + t], sv[g * 8 + t + 4]];
        acc = mma_bf16(acc, p, v);
        sync_threads();
    }
    o[b + g * 8 + 2 * t] = acc[0] / d0;
    o[b + g * 8 + 2 * t + 1] = acc[1] / d0;
    o[b + (g + 8) * 8 + 2 * t] = acc[2] / d1;
    o[b + (g + 8) * 8 + 2 * t + 1] = acc[3] / d1;
}

} // verus!
