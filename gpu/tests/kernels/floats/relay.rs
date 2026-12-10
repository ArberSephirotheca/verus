// A float handed on round by round, through a shared array of floats: values/relay.rs with
// `f32` cells and one multiplication before the rounds. The invariant names the float local
// by `entry(s)[..]`, a float; the `ensures` says what the rounds leave in `out`, and its
// proof speaks of the cells at the entry of each phase (`at(s, p)[i]`) as floats.
// CUDA:
//   __shared__ float s[64];
//   s[threadIdx.x] = x[threadIdx.x] * 2.0f;
//   __syncthreads();
//   float v = s[threadIdx.x];
//   for (unsigned r = 0; r < n; r++) {
//     s[threadIdx.x] = v;
//     __syncthreads();
//     v = s[threadIdx.x];
//   }
//   out[threadIdx.x] = v;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub proof fn unchanged(cell: spec_fn(int) -> f32, r: nat)
    requires
        forall|p: int| 1 <= p <= r ==> cell(p + 1) == #[trigger] cell(p),
    ensures
        cell(1 + r as int) == cell(1),
    decreases r,
{
    if r > 0 {
        unchanged(cell, (r - 1) as nat);
    }
}

kernel fn relay(n: u32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        64 <= x.len(),
        64 <= out.len(),
    ensures
        forall|i: int| 0 <= i < 64 ==> #[trigger] out[i] == fmul(old(x)[i], 2.0f32)
        by {
            assert forall|i: int| 0 <= i < 64 implies #[trigger] out[i] == fmul(old(x)[i], 2.0f32) by {
                let cell = |p: int| at(s, p)[i];
                assert forall|p: int| 1 <= p <= n implies cell(p + 1) == #[trigger] cell(p) by {}
                unchanged(cell, n as nat);
                assert(at(out, n + 2)[i] == at(s, n + 1)[i]);
                assert(at(s, 1)[i] == fmul(old(x)[i], 2.0f32));
            }
        },
{
    let s = shared_buf::<f32>(64);
    s[thread_idx()] = x[thread_idx()] * 2.0;
    sync_threads();
    let mut v: f32 = s[thread_idx()];
    for r in 0..n
        invariant
            v == entry(s)[thread_idx() as int],
    {
        s[thread_idx()] = v;
        sync_threads();
        v = s[thread_idx()];
    }
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let out = dev.alloc(64);
    dev.upload(&x, 5, float_as_uint(1.5));
    relay::launch(&mut dev, 1, 64, 3, &x, &out);
    assert(relay::block(0));
    let a = uint_as_float(dev.download(&out, 5));
    assert(a == fmul(1.5f32, 2.0f32));
}

} // verus!
