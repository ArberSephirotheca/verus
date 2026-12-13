// The kernel of rounds_max.rs with a host that claims the lane two away for round 0 (thread
// 39) where the shuffle by 1 names the neighbour (thread 36). The launch says the lane that
// the mask names: rejected at the claim.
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
    // round 0 on cells 37 and 39, where the kernel shuffles by 1
    assert(r == fmax( //~ ERROR[msg:assertion failed]
        fmax(neg_inf(), fmax(f32_of_bits(xm(37)), f32_of_bits(xm(39)))),
        fmax(f32_of_bits(xm(101)), f32_of_bits(xm(100))),
    ));
}

} // verus!
