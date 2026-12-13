// A float that a loop carries across its rounds, with a shuffle in every round: a thread
// takes the maximum of its value of the round and its neighbour's (`__shfl_xor_sync` by 1)
// and keeps a running maximum. The author writes no invariant (RFC 0015, stage 3): what the
// local holds at the head of a round is the kernel's function `m_at` of the round and the
// thread, and what a thread supplies to the shuffle of a round is `shfl_0`, which a lane
// that reads another lane gets of that lane. The kernel shows at the shuffle that the lane
// supplies what it says every lane supplies; `m_at_is` and `shfl_is` unfold a round for the
// host. The block is two complete warps, as the contract says: the lane that a mask names is
// then a thread of the block. The host learns the cell of thread 37 (lane 5 of the second
// warp, which reads lane 4 of it) after two rounds.
// CUDA:
//   float m = -INFINITY;
//   for (unsigned r = 0; r < rounds; r++) {
//     float v = x[64 * r + threadIdx.x];
//     m = fmaxf(m, fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1)));
//   }
//   out[threadIdx.x] = m;
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pair_max(x: &Buf<f32>, out: &Buf<f32>, rounds: u32)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        rounds <= 4,
        64 * rounds <= x.len(),
        64 <= out.len(),
{
    let mut m: f32 = uint_as_float(0xff80_0000);
    for r in 0..rounds {
        let v = x[64 * r + thread_idx()];
        let w = v.max(shfl_xor(v, 1));
        m = m.max(w);
    }
    out[thread_idx()] = m;
}

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    let ghost before = dev;
    pair_max::launch(&mut dev, 1, 64, &x, &out, 2);
    let ghost xm = |i: int| before.mem(x.id(), i);
    assert(pair_max::out_cell(0, 37));
    let r = uint_as_float(dev.download(&out, 37));
    proof {
        assert(5u32 ^ 1u32 == 4u32) by (bit_vector);
        assert(xor_lane(5, 1) == 4);
        pair_max::m_at_is(xm, 0, 37);
        pair_max::m_at_is(xm, 1, 37);
        pair_max::m_at_is(xm, 2, 37);
        pair_max::shfl_is(xm, 0, 37);
        pair_max::shfl_is(xm, 0, 36);
        pair_max::shfl_is(xm, 1, 37);
        pair_max::shfl_is(xm, 1, 36);
    }
    // round 0 on cells 37 and 36, round 1 on cells 101 and 100
    assert(r == fmax(
        fmax(neg_inf(), fmax(f32_of_bits(xm(37)), f32_of_bits(xm(36)))),
        fmax(f32_of_bits(xm(101)), f32_of_bits(xm(100))),
    ));
}

} // verus!
