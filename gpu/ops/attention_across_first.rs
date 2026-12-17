// An implementation of `gpu/spec/attention.rs`, the kernel of attention_beside_first.rs with every sum
// and every maximum taken in another order: a lane combines its own four numbers in other pairs,
// then with the lane two across, then with the one beside it. The two kernels leave other bits
// on a device. The specification holds for both, and the proof is shared but for the order.
use crate::gpu::*;
use crate::host::*;
use crate::spec::attention::*;
use vstd::prelude::*;

#[path = "attention_orders.rs"]
mod orders;
#[path = "attention_proof.rs"]
mod proof;
use orders::*;
use proof::{own, reaches_all};

verus! {

kernel fn attend(q: &Buf, kt: &Buf, vt: &Buf, o: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4096,
        q.len() == 128,
        128 * tiles <= kt.len(),
        128 * tiles <= vt.len(),
        o.len() == 128,
{
    let sk = shared_buf(128);
    let sv = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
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
        let mut n0 = s0[0].max(s1[0]).max(s0[1]).max(s1[1]);
        let mut n1 = s0[2].max(s1[2]).max(s0[3]).max(s1[3]);
        n0 = n0.max(shfl_xor(n0, 2));
        n0 = n0.max(shfl_xor(n0, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        // what was accumulated so far, rescaled to the new maximum
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
        // the sum of the weights of each row over the sixteen keys of the tile
        let mut w0 = ((s1[1] - m0).exp2() + (s1[0] - m0).exp2()) + ((s0[1] - m0).exp2() + (s0[0] - m0).exp2());
        let mut w1 = ((s1[3] - m1).exp2() + (s1[2] - m1).exp2()) + ((s0[3] - m1).exp2() + (s0[2] - m1).exp2());
        w0 = w0 + shfl_xor(w0, 2);
        w0 = w0 + shfl_xor(w0, 1);
        w1 = w1 + shfl_xor(w1, 2);
        w1 = w1 + shfl_xor(w1, 1);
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
    o[g * 8 + 2 * t] = acc[0] / d0;
    o[g * 8 + 2 * t + 1] = acc[1] / d0;
    o[(g + 8) * 8 + 2 * t] = acc[2] / d1;
    o[(g + 8) * 8 + 2 * t + 1] = acc[3] / d1;
}

// ---- the order in which the four lanes of a query combine what they have

pub open spec fn first() -> u32 {
    2
}

pub open spec fn second() -> u32 {
    1
}

pub open spec fn max4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    fmax(fmax(fmax(a, c), b), d)
}

pub open spec fn sum4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    fadd(fadd(d, c), fadd(b, a))
}

proof fn four_lanes(lane: nat)
    requires
        lane < 32,
    ensures
        reaches_all(lane),
{
    let x = lane as u32;
    assert(x < 32 ==> (x ^ 1) < 32 && (x ^ 2) < 32 && ((x ^ 1) ^ 2) < 32) by (bit_vector);
    assert(x < 32 ==> (x ^ 1) / 4 == x / 4 && (x ^ 2) / 4 == x / 4 && ((x ^ 1) ^ 2) / 4 == x / 4) by (bit_vector);
    assert(x % 4 != (x ^ 1) % 4 && x % 4 != (x ^ 2) % 4 && x % 4 != ((x ^ 1) ^ 2) % 4) by (bit_vector);
    assert((x ^ 1) % 4 != (x ^ 2) % 4 && (x ^ 1) % 4 != ((x ^ 1) ^ 2) % 4 && (x ^ 2) % 4 != ((x ^ 1) ^ 2) % 4) by (bit_vector);
}

proof fn max4_is(x: spec_fn(int) -> f32, b: int, t: int)
    requires
        0 <= t < 4,
    ensures
        max_of(own(b, t), x, max4(x(b + 2 * t), x(b + 2 * t + 1), x(b + 2 * t + 8), x(b + 2 * t + 9))),
{
    let k = b + 2 * t;
    max_one(x, k);
    max_one(x, k + 1);
    max_one(x, k + 8);
    max_one(x, k + 9);
    let two = set![k].union(set![k + 8]);
    let three = two.union(set![k + 1]);
    max_both(set![k], set![k + 8], x, x(k), x(k + 8));
    max_both(two, set![k + 1], x, fmax(x(k), x(k + 8)), x(k + 1));
    max_both(three, set![k + 9], x, fmax(fmax(x(k), x(k + 8)), x(k + 1)), x(k + 9));
    assert(three.union(set![k + 9]) =~= own(b, t));
}

proof fn sum4_is(x: spec_fn(int) -> f32, t: int)
    requires
        0 <= t < 4,
    ensures
        sum_of(own(0, t), x, sum4(x(2 * t), x(2 * t + 1), x(2 * t + 8), x(2 * t + 9))),
{
    let k = 2 * t;
    sum_one(x, k);
    sum_one(x, k + 1);
    sum_one(x, k + 8);
    sum_one(x, k + 9);
    let (high, low) = (set![k + 9].union(set![k + 8]), set![k + 1].union(set![k]));
    sum_both(set![k + 9], set![k + 8], x, x(k + 9), x(k + 8));
    sum_both(set![k + 1], set![k], x, x(k + 1), x(k));
    sum_both(high, low, x, fadd(x(k + 9), x(k + 8)), fadd(x(k + 1), x(k)));
    assert(high.union(low) =~= own(0, t));
}

pub struct Impl;

impl Attention for Impl {
    fn run(dev: &mut Device, q: &Buf, k: &Buf, v: &Buf, o: &Buf, tiles: u32) {
        let ghost g = held(*dev, q, k, v);
        attend::launch(dev, 1, 32, q, k, v, o, tiles);
        proof {
            assert forall|i: int| 0 <= i < 128 implies g.result(i / 8, i % 8, tiles as nat, f32_of_bits(#[trigger] dev.mem(o.id(), i))) by {
                // number (r, c) is element e of the register of the lane that holds it
                let r = i / 8;
                let c = i % 8;
                let lane = ((r % 8) * 4 + c / 2) as nat;
                let e = (c % 2 + if r < 8 { 0int } else { 2int }) as nat;
                assert(mma_row(lane, e) == r && mma_col(lane, e) == c);
                assert(attend::o_cell(0, lane));
                proof::lane_holds(g, tiles as nat, lane, e);
            }
        }
    }
}

} // verus!
