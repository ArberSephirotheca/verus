// A float kept in a local across barriers. Every round scales a tile of 64 floats into a
// shared array; after the barrier every thread takes the maximum of its local and the cell
// of its right neighbour. What the local holds at the head of a round is said by a loop
// invariant `m == e`, as for integers (values/tiles.rs); `old(x)[i]` is a float there, and
// the operations have the model's names (`fmul`, `fmax`). The local starts at minus infinity,
// written by its bits. The host learns the running maximum of one column.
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

/// The device's maximum of cell `c` of the first `t` tiles of 64 cells, tile after tile.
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
            m == running_max(|i: int| fmul(old(x)[i], scale), (thread_idx() + 1) % 64, t as nat),
    {
        s[thread_idx()] = x[t * 64 + thread_idx()] * scale;
        sync_threads();
        m = m.max(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = m;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    dev.upload(&x, 4, float_as_uint(1.5));
    dev.upload(&x, 68, float_as_uint(0.5));
    tile_max::launch(&mut dev, 1, 64, 2, 2.0, &x, &out);
    assert(tile_max::out_cell(0, 3));  // block 0, thread 3: column 4 of both tiles
    proof {
        reveal_with_fuel(running_max, 3);
    }
    let r = uint_as_float(dev.download(&out, 3));
    assert(r == fmax(fmax(neg_inf(), fmul(1.5f32, 2.0f32)), fmul(0.5f32, 2.0f32)));
}

} // verus!
