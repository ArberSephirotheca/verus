// The kernel of tile_max.rs with an invariant that leaves out the scaling. It is an ordinary
// loop invariant: Verus checks it against what the body computes, `fmax(m, fmul(x, scale))`,
// and rejects it.
// CUDA:
//   __shared__ float s[64];
//   float m = -INFINITY;
//   for (unsigned t = 0; t < n; t++) {
//     s[threadIdx.x] = x[t * 64 + threadIdx.x] * scale;
//     __syncthreads();
//     m = fmaxf(m, s[(threadIdx.x + 1) % 64]);
//     __syncthreads();
//   }
//   out[threadIdx.x] = m;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

pub open spec fn running_max(x: spec_fn(int) -> f32, c: nat, t: nat) -> f32
    decreases t,
{
    if t == 0 {
        neg_inf()
    } else {
        fmax(running_max(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}

kernel fn tile_max(n: u32, scale: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf::<f32>(64);
    let mut m: f32 = uint_as_float(0xff80_0000);
    for t in 0..n
        invariant
            m == running_max(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat), //~ ERROR[msg:invariant not satisfied at end of loop body]
    {
        s[thread_idx()] = x[t * 64 + thread_idx()] * scale;
        sync_threads();
        m = m.max(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = m;
}

} // verus!
